#!/usr/bin/env bash
# Start the engine in a container with the measured four-lane configuration.
#
# Required environment:
#   IMAGE         container image providing PyTorch, Triton, CUDA 13 and the vLLM
#                 native libraries (see README "Requirements")
#   MODEL_DIR     converted checkpoint directory (read-only)
#   DFLASH_DIR    DFlash2 drafter directory (required for Qwen3.8 or tree mode)
#   KEY_FILE      file holding the API key clients must send as a Bearer token
# Optional:
#   MODEL_CONFIG  config.json overriding the checkpoint's (e.g. Top10 + shared expert)
#   WORKSPACE     writable directory for logs, Triton cache and optimizer output
#   PORT (8000)   BIND (127.0.0.1)   NAME (ember)   ACTIVE (4)
#   SPECULATION (mtp)  set tree for experimental best-first tree decoding
#   QWEN4_VERIFY_GRAPH (0)  graph MTP (1 to 3, or adaptive) and all target rows
#   QWEN4_GRAPH_BATCH (0)   combine 2 to 4 short requests in the MTP-1 verifier
#   QWEN4_DRAFT_MXFP8 (0)   use native MXFP8 activations for draft logits only
#   QWEN4_GROUPED (0)       group routed W4A16 expert jobs in verification and prefill
#   QWEN4_FUSED_HC (0)      fuse Qwen4 HC residual and normalization steps
#   QWEN4_GRAPH_LIMIT (32768) largest request eligible for the graph
#   QWEN4_GREEDY (0)        set 1 for target-only text decoding (1-2 active requests)
#   QWEN4_LORA_DIR          immutable PEFT trial25 adapter (one per server)
#   QWEN4_DRAFT_TOKENS (2)  1, 2, 3 or adaptive
#   QWEN4_CUDA_GRAPHS (0)   capture Qwen4 GDN decode blocks
#   QWEN4_TARGET_BATCH (0)  enable experimental Qwen4 target batching
set -euo pipefail
case "${SPECULATION:-mtp}" in mtp|tree) ;; *) echo 'SPECULATION must be mtp or tree' >&2; exit 1 ;; esac
: "${IMAGE:?}" "${MODEL_DIR:?}" "${KEY_FILE:?}"
[[ -d "$MODEL_DIR" && -s "$KEY_FILE" ]] || { echo 'Check MODEL_DIR and KEY_FILE' >&2; exit 1; }
model_type="$(python3 - "${MODEL_CONFIG:-$MODEL_DIR/config.json}" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    print(json.load(f)['text_config'].get('model_type',''))
PY
)"
execution_mode=continuous_mtp
mtp_batch=1
active=${ACTIVE:-4}
case "${QWEN4_GREEDY:-0}" in
  0) ;;
  1)
    [[ "$model_type" == qwen4_moe_text && "${SPECULATION:-mtp}" == mtp && -z "${DFLASH_DIR:-}" && "${QWEN4_TARGET_BATCH:-0}" == 0 ]] || {
      echo 'QWEN4_GREEDY requires Qwen4 without tree, DFlash or target batching' >&2; exit 1; }
    active=${ACTIVE:-2}
    [[ "$active" == 1 || "$active" == 2 ]] || { echo 'QWEN4_GREEDY accepts ACTIVE=1 or 2' >&2; exit 1; }
    execution_mode=continuous_greedy
    mtp_batch=0 ;;
  *) echo 'QWEN4_GREEDY must be 0 or 1' >&2; exit 1 ;;
esac
draft_options=()
if [[ "$model_type" != qwen4_moe_text || "${SPECULATION:-mtp}" == tree || -n "${DFLASH_DIR:-}" ]]; then
  : "${DFLASH_DIR:?}"
  [[ -d "$DFLASH_DIR" ]] || { echo 'Check DFLASH_DIR' >&2; exit 1; }
  draft_options=(-v "$DFLASH_DIR:/dflash:ro" -e SPARK_DFLASH_DIR=/dflash)
fi
gpu_options=(--gpus all)
if [[ -n "${GPU_DEVICE:-}" ]]; then
  gpu_options=(--device "$GPU_DEVICE")
fi
if [[ "$model_type" == qwen4_moe_text ]]; then
  if [[ "${QWEN4_TARGET_BATCH:-0}" == 1 && "${SPECULATION:-mtp}" != mtp ]]; then
    echo 'QWEN4_TARGET_BATCH requires SPECULATION=mtp' >&2
    exit 1
  fi
  if [[ "${QWEN4_VERIFY_GRAPH:-0}" == 1 ]]; then
    [[ "$execution_mode" == continuous_mtp && "${SPECULATION:-mtp}" == mtp && -z "${DFLASH_DIR:-}" && "${QWEN4_TARGET_BATCH:-0}" == 0 && "${QWEN4_DRAFT_TOKENS:-1}" =~ ^([123]|adaptive)$ ]] || {
      echo 'QWEN4_VERIFY_GRAPH requires MTP without DFlash or alternate batching' >&2; exit 1; }
    mtp_batch=0
    QWEN4_DRAFT_TOKENS=${QWEN4_DRAFT_TOKENS:-1}
    if [[ "${QWEN4_GRAPH_BATCH:-0}" == 1 ]]; then
      [[ "$QWEN4_DRAFT_TOKENS" =~ ^(1|adaptive)$ && "$active" =~ ^[234]$ ]] || {
        echo 'QWEN4_GRAPH_BATCH requires one draft or adaptive and ACTIVE=2, 3 or 4' >&2; exit 1; }
      mtp_batch=1
    fi
  fi
  qwen4_id=qwen4-35b-a3b-gb10
  if [[ -n "${QWEN4_LORA_DIR:-}" ]]; then
    [[ -s "$QWEN4_LORA_DIR/adapter_config.json" && -s "$QWEN4_LORA_DIR/adapter_model.safetensors" ]] || { echo 'Check QWEN4_LORA_DIR' >&2; exit 1; }
    draft_options+=(-v "$QWEN4_LORA_DIR:/adapter:ro" -e SPARK_QWEN4_LORA_DIR=/adapter)
    qwen4_id=qwen4-35b-a3b-heretic
  fi
  model_options=(-e SPARK_MODEL_ID="${MODEL_ID:-$qwen4_id}"
    -e SPARK_QWEN4_DRAFT_MXFP8="${QWEN4_DRAFT_MXFP8:-0}" -e SPARK_QWEN4_GROUPED="${QWEN4_GROUPED:-0}"
    -e SPARK_QWEN4_FUSED_HC="${QWEN4_FUSED_HC:-0}"
    -e SPARK_QWEN4_VERIFY_GRAPH="${QWEN4_VERIFY_GRAPH:-0}" -e SPARK_QWEN4_GRAPH_LIMIT="${QWEN4_GRAPH_LIMIT:-32768}"
    -e SPARK_QWEN4_TOKENIZER_DIR=/model -e HF_HOME=/workspace/cache/huggingface -e CUTE_DSL_ARCH=sm_121a
    -e SPARK_QWEN4_CUDA_GRAPHS="${QWEN4_CUDA_GRAPHS:-0}"
    -e SPARK_QWEN4_TARGET_BATCH="${QWEN4_TARGET_BATCH:-0}"
    -e SPARK_MOE_STRATEGY=heuristic -e SPARK_DRAFT_TOKENS="${QWEN4_DRAFT_TOKENS:-2}" -e SPARK_DRAFT_TOPK=8
    -e SPARK_DFLASH_WEIGHTS=bf16 -e SPARK_DFLASH_GRAPH="${QWEN4_DFLASH_GRAPH:-0}"
    -e SPARK_LONG_WARMUP_TOKENS="${LONG_WARMUP_TOKENS:-0}")
else
  model_options=(-e SPARK_MODEL_ID="${MODEL_ID:-qwen3.8-flash-next-gb10}"
    -e SPARK_DRAFT_TOKENS=2 -e SPARK_LONG_WARMUP_TOKENS="${LONG_WARMUP_TOKENS:-12480}"
    -e SPARK_MOE_STRATEGY=tuned_top10_v1 -e SPARK_DRAFT_TOPK=10
    -e SPARK_DRAFT_FP8=1 -e SPARK_DRAFT_FP4=1
    -e SPARK_DRAFT_VOCAB_PATH=/runtime/draft-vocab-65536-v2.json
    -e SPARK_DRAFT_VOCAB_SHA256=31261e3a17c360f86bf5b43bb087739935f63527ef9cc4e40e38ddde9dcc8a64)
fi
repo="$(cd "$(dirname "$0")/.." && pwd)"
workspace="${WORKSPACE:-$repo/workspace}"
mkdir -p "$workspace/logs/api" "$workspace/cache/triton"
workspace="$(cd "$workspace" && pwd)"
lab="$(mktemp -d "$workspace/lab-XXXXXXXX")"
if docker inspect "${NAME:-ember}" >/dev/null 2>&1; then echo 'Container name already exists; choose another NAME' >&2; exit 1; fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then echo 'GPU already has a compute workload' >&2; exit 1; fi
baseline_swap="$(python3 - <<'PY'
from pathlib import Path
m={k:int(v.split()[0]) for k,v in (x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())}
if m['MemAvailable']<110*1024**2:raise SystemExit('Insufficient initial memory headroom')
print(m['SwapTotal']-m['SwapFree'])
PY
)"

config_mount=()
if [[ -n "${MODEL_CONFIG:-}" ]]; then config_mount=(-v "$MODEL_CONFIG:/model/config.json:ro"); fi
deps_mount=()
if [[ -n "${CUTLASS_ROOT:-}" ]]; then deps_mount=(-v "$CUTLASS_ROOT:/deps:ro" -e SPARK_CUTLASS_DSL_DIR=/deps/nvidia_cutlass_dsl/dsl_packages); fi

cid="$(docker run -d --name "${NAME:-ember}" --label io.ember.engine=true --restart no "${gpu_options[@]}" --ipc=host \
  --memory 96g --memory-swap 96g --stop-timeout 30 \
  -p "${BIND:-127.0.0.1}:${PORT:-8000}:8000" \
  -e PYTHONPATH=/runtime:/deps -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 \
  -e TOKENIZERS_PARALLELISM=false -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e TRITON_CACHE_DIR=/workspace/cache/triton -e SPARK_LAB_DIR=/lab \
  -e SPARK_KEY_FILE=/secrets/api.key -e SPARK_API_AUDIT=/workspace/logs/api/requests.jsonl \
  -e SPARK_EXECUTION_MODE="$execution_mode" -e SPARK_MTP_BATCH="$mtp_batch" \
  -e SPARK_SPECULATION="${SPECULATION:-mtp}" \
  -e SPARK_MAX_ACTIVE="$active" -e SPARK_MAX_QUEUED=1 \
  -e SPARK_MAX_CONTEXT=262144 -e SPARK_MAX_OUTPUT=0 -e SPARK_TOTAL_CONTEXT=1048576 \
  -e SPARK_PREPARE_WORKERS=2 -e SPARK_PREFILL_CHUNK=2048 -e SPARK_QUEUE_TIMEOUT_SECONDS=120 \
  -e SPARK_MTP_POLICY=acceptance "${model_options[@]}" \
  -e SPARK_LOW_SYNC=1 -e SPARK_BORROWED_CACHE=0 -e SPARK_QSA_PREFILL_MODE=predecoded \
  -e SPARK_HC_FUSED=1 -e SPARK_HEAD_ROWS=1 -e SPARK_MTP_PAD=1 -e SPARK_DRAFT_BATCH=1 -e SPARK_LAZY_CLONE=1 \
  -e SPARK_ROW_GEMV=1 -e SPARK_ROW_GEMV_DEEP=1 \
  -e SPARK_VERIFY_ROWS=8 -e SPARK_SHARED_GRAPH_POOL=1 \
  -e SPARK_DFLASH_BLOCK=8 -e SPARK_DFLASH_BATCH=0 "${draft_options[@]}" \
  -v "$repo/runtime:/runtime:ro" -v "$workspace:/workspace" -v "$lab:/lab" \
  -v "$MODEL_DIR:/model:ro" "${config_mount[@]}" \
  "${deps_mount[@]}" \
  -v "$KEY_FILE:/secrets/api.key:ro" \
  -w /runtime --entrypoint python3 "$IMAGE" -u -m serve)"
python3 - "$repo/scripts/watch_memory.py" "$cid" "$baseline_swap" "$lab/guard.ready" "$lab/guard.log" <<'PY'
import subprocess,sys,time
from pathlib import Path
script,cid,swap,ready,log=sys.argv[1:]
try:
 with open(log,'xb') as stream:
  process=subprocess.Popen([sys.executable,script,cid,swap,ready],stdout=stream,stderr=stream,stdin=subprocess.DEVNULL,start_new_session=True)
 for _ in range(50):
  if process.poll() is not None:raise RuntimeError('Memory guard exited during startup')
  if Path(ready).exists():break
  time.sleep(.2)
 else:raise RuntimeError('Memory guard startup timeout')
except BaseException:
 subprocess.run(['docker','stop','--timeout','30',cid],check=True,timeout=45)
 raise
print(cid)
PY
