"""Build fixed-size groups of routes to one expert without a host sync."""
import torch


def group_routes(ids,experts,tile=16):
    if tile not in (16,32,64) or not ids.numel() or experts<1:
        raise ValueError('Expected nonempty routes and a supported grouping size')
    # On-device integer indices only. Sort order within one expert is
    # irrelevant because the final reduction uses original routing slots.
    flat=ids.flatten().to(torch.int32)
    keys,order=flat.sort()
    dev=flat.device
    bounds=torch.searchsorted(keys,torch.arange(experts+1,device=dev,dtype=torch.int32),out_int32=True)
    tiles=(bounds[1:]-bounds[:-1]+tile-1)//tile
    ends=tiles.cumsum(0,dtype=torch.int32)
    # At most one incomplete tile per expert, with no .item() in capture.
    count=min(len(flat),(len(flat)+tile-1)//tile+experts-1)
    blocks=torch.arange(count,device=dev,dtype=torch.int32)
    owners=torch.searchsorted(ends,blocks,right=True,out_int32=True)
    safe=owners.clamp_max(experts-1).long()
    starts=(ends-tiles).index_select(0,safe)
    first=bounds.index_select(0,safe)+(blocks-starts)*tile
    source=first[:,None]+torch.arange(tile,device=dev,dtype=torch.int32)
    valid=(owners[:,None]<experts)&(source<bounds[1:].index_select(0,safe)[:,None])
    slots=order.index_select(0,source.flatten().clamp(0,len(flat)-1)).int().view(count,tile)
    return owners.masked_fill(owners==experts,-1), slots.masked_fill(~valid,-1)
