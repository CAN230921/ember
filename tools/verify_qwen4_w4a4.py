"""Compile SM121 kernels offline, or compare GPU W4A4 with a Torch oracle."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'runtime'))

EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 256, 2048, 512, 8


def compile_only(rows):
    import cutlass.cute as cute
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from moe_upfirst import BF16, F32, I32, U8, _entry, _ordered_finalize

    h,i,e,k = HIDDEN,INTERMEDIATE,EXPERTS,TOP_K
    program,scratch,_ = _entry(rows,h,i,2*i,e,k,torch.device('cuda'),True)
    dtype_map = {torch.int32:I32,torch.float32:F32,torch.uint8:U8,torch.bfloat16:BF16}
    pt,pw,wk,meta,aq1,sf1,hb,aq2,sf2,parts = [(shape,dtype_map[dtype]) for shape,dtype in scratch]

    def as_words(spec):
        shape,_ = spec
        return ((shape[0]//4,),I32)

    arguments = [
        ((rows*k,),I32),((rows*k,),F32),((rows,h),BF16),
        ((e*2*i*h//2,),U8),((e*2*i*h//64,),I32),((e*2,),F32),
        ((e*h*i//2,),U8),((e*h*i//64,),I32),((e,),F32),((1,),F32),((1,),F32),
        pt,pw,wk,meta,as_words(aq1),aq1,as_words(sf1),sf1,hb,
        as_words(aq2),aq2,as_words(sf2),sf2,parts,
    ]
    fake = [cute.runtime.make_fake_compact_tensor(
        dtype,shape,stride_order=tuple(reversed(range(len(shape)))),assumed_align=16,
    ) for shape,dtype in arguments]
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    cute.compile(program,*fake,stream,options='--enable-tvm-ffi')
    source = ASTSource(_ordered_finalize,
                       signature={'PART':'*bf16','WEIGHT':'*fp32','IDS':'*i32','OUT':'*bf16'},
                       constexprs={'H':h,'E':e,'TOPK':k,'BLOCK':256})
    triton.compile(source,target=GPUTarget('cuda',121,32),options={'num_warps':4})


def dequantize_activation(x, input_scale):
    """Numerical reference for the two E2M1 activation quantizers."""
    grouped = x.float().reshape(len(x),-1,16)
    group_scale = (grouped.abs().amax(-1,keepdim=True)/(6*input_scale)).clamp(max=448)
    group_scale = group_scale.to(torch.float8_e4m3fn).float()*input_scale
    magnitude = grouped.abs()/torch.where(group_scale>0,group_scale,1)
    levels = torch.tensor([0,.5,1,1.5,2,3,4,6],device=x.device)
    # Midpoints between adjacent levels round to the even E2M1 encoding.
    for index in range(7):
        halfway = float((levels[index]+levels[index+1])/2)
        take_upper = magnitude>=halfway if index%2 else magnitude>halfway
        if index==0:
            codes = take_upper.long()
        else:
            codes = codes + take_upper
    return (levels[codes]*grouped.sign()*group_scale).reshape_as(x)


def dense_oracle(inputs, ids, routing, weights, first_scale, second_scale):
    encoded = dequantize_activation(inputs,first_scale)
    output = torch.zeros_like(inputs,dtype=torch.float32)
    for slot in range(ids.shape[1]):
        expert = ids[0,slot].item()
        if expert not in weights:
            continue
        up,gate,down = weights[expert]
        up = (encoded@up.T).bfloat16().float()
        gate = (encoded@gate.T).bfloat16().float()
        mixed = (torch.nn.functional.silu(gate)*up).bfloat16()
        projected = dequantize_activation(mixed,second_scale)@down.T
        output = torch.addcmul(output,projected.bfloat16().float(),routing[:,slot,None])
    return output.bfloat16()


def check_gpu(rows):
    from engine.ops.m0_refs import nvfp4_dequant
    from engine.ops.qwen4_w4a4 import swizzle_expert_scales
    from moe_upfirst import run_moe_w4a4

    h,i,e,k = HIDDEN,INTERMEDIATE,EXPERTS,TOP_K
    raw13 = torch.zeros((e,2*i,h//2),dtype=torch.uint8,device='cuda')
    raw2 = torch.zeros((e,h,i//2),dtype=torch.uint8,device='cuda')
    scale13 = torch.zeros((e,2*i,h//16),dtype=torch.uint8,device='cuda')
    scale2 = torch.zeros((e,h,i//16),dtype=torch.uint8,device='cuda')
    alpha13 = torch.ones(e,2,device='cuda')
    alpha2 = torch.ones(e,device='cuda')
    rng = torch.Generator().manual_seed(221)
    first_scale,second_scale = 0.0625,0.125
    active = [0,1,10,64,127,128,255]
    oracle_weights = {}
    for expert in active:
        parts = []
        for tensor,scales,global_scale in (
            (raw13[expert,:i],scale13[expert,:i],.03125),
            (raw13[expert,i:],scale13[expert,i:],.125),
            (raw2[expert],scale2[expert],.0625),
        ):
            raw = torch.randint(0,256,tensor.shape,dtype=torch.uint8,generator=rng)
            blocks = torch.randint(24,43,scales.shape,dtype=torch.uint8,generator=rng)
            tensor.copy_(raw)
            scales.copy_(blocks)
            parts.append(nvfp4_dequant(raw,blocks.view(torch.float8_e4m3fn),torch.tensor(global_scale)))
        alpha13[expert,0] = .03125*first_scale
        alpha13[expert,1] = .125*first_scale
        alpha2[expert] = .0625*second_scale
        oracle_weights[expert] = parts
    inputs = (torch.randint(-8,9,(rows,h),generator=rng).float()/16).bfloat16()
    # The slot carrying an out-of-bank expert must contribute zero.
    ids = torch.tensor(active+[256],dtype=torch.int32).repeat(rows,1)
    routing = torch.arange(1,k+1,dtype=torch.float32).repeat(rows,1)/36
    expected = dense_oracle(inputs,ids,routing,oracle_weights,first_scale,second_scale)
    out = torch.empty_like(inputs,device='cuda')
    run_moe_w4a4(inputs.cuda(),ids.cuda(),routing.cuda(),raw13,swizzle_expert_scales(scale13),alpha13,
                raw2,swizzle_expert_scales(scale2),alpha2,torch.tensor([1/first_scale],device='cuda'),
                torch.tensor([1/second_scale],device='cuda'),out)
    actual = out.cpu()
    torch.testing.assert_close(actual,expected,rtol=.025,atol=.003)
    return float((actual.float()-expected.float()).abs().max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile-only',action='store_true')
    parser.add_argument('--rows',type=int,nargs='+',default=[1,64])
    args = parser.parse_args()
    if any(rows<1 for rows in args.rows):
        parser.error('--rows values must be positive')
    for rows in args.rows:
        if args.compile_only:
            compile_only(rows)
            result = {'rows':rows,'compiled':True}
        else:
            if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(12,1):
                raise RuntimeError('The W4A4 operator check requires SM121')
            result = {'rows':rows,'max_absolute_error':check_gpu(rows)}
        print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
