# Ember

面向 **NVIDIA DGX Spark（GB10，SM121）** 的 **Qwen3.8 Flash Next** 推理引擎，提供 OpenAI 兼容的 HTTP/SSE 接口，支持工具调用和思考预算。

[English](README.md)

> **状态：0.1.2，实验性。** HTTP/SSE 服务面向 Qwen3.8 Flash Next 和 DGX Spark。Qwen4 有单独的离线文本参考入口。测试结果见 [验证记录](docs/VALIDATION.md)。

## 主要技术

| 方向 | 内容 |
| --- | --- |
| 投机解码 | 原生 MTP 头 + DFlash2 块草稿器（NVFP4 权重、融合 Triton 内核），成本模型在两者间选择，单路 8 行验证 |
| MoE | SM121 W4A4 路由专家 MoE（NVFP4 激活 × NVFP4 权重，CuTe DSL），确定性 tactic 表，router/indexer 逐行 GEMV 合并 |
| 并发 | 四路连续批处理，MTP 目标和草稿跨路、跨时间合批；上下文上限每路 262,144 token、共享 1,048,576 |
| 状态与缓存 | GDN 状态只克隆被接受部分、请求私有状态 arena、CUDA Graph 通过间接描述符读请求状态、多分支写时复制前缀缓存 |
| 内核 | CUDA（INT8 输出头、FP8 量化、共享 epilogue）与 Triton（GDN、QSA 稀疏注意力、超连接、KV、DFlash） |
| 服务 | 思考预算（low/medium/high）、防重复、工具 Schema 校验、取消、有界队列 |

## 性能

同一台 DGX Spark、同一份转换后的检查点、同一套合成 Agent 负载（多步工具调用，温度 0，关闭思考，每次最多 1024 输出 token）。吞吐为全部输出 token 除以墙钟时间，两次中位数，多路为合计。

| 并发 | Ember | vLLM（开发版） | llama.cpp |
| --- | ---: | ---: | ---: |
| 1 | **40.1** tok/s | 32.8 | 23.1 |
| 2 | **46.4** | 37.2 | 22.5 |
| 4 | **56.7** | 48.2 | 37.5 |

单路代码修复场景的 decode（SSE，扣除首个 chunk 前的时间）：**55.7** / 46.2 / 26.4 tok/s。

三个引擎的草稿器、缓存和上下文上限不同，输出序列也不同；工具为模拟执行；每格跑 2 次；vLLM 为 GB10 开发版。详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 和 [benchmarks/](benchmarks/)。

## 运行要求

- NVIDIA DGX Spark（GB10，SM121），CUDA 13，支持 SM121 的 `nvcc`。
- 容器镜像需含 PyTorch、Triton、`transformers` 和 `nvidia-cutlass-dsl` 4.7.1。引擎还会从 GB10 版 vLLM 加载三个编译算子（`_C` 的 `cutlass_scaled_mm`、`_moe_C` 的 `topk_softmax`、确定性 `persistent_topk`）；不在 `vllm/` 下时用 `ENGINE_NATIVE_KERNEL_DIR` 指定。
- 权重：
  - 目标模型：`nvidia/Qwen3.8-Flash-Next-NVFP4` 转换为本引擎格式（三值 PLE 表；FP8 投影和 INT8 输出头由官方 BF16 重新生成；Top10 + 共享专家配置）；
  - 草稿器：`incoai/Qwen3.8-Flash-Next-DFlash2`，加载时量化为 NVFP4。

  已提供 [`tools/convert_checkpoint.py`](tools/convert_checkpoint.py)，可从官方检查点直接生成引擎格式，步骤与量化细节见 [权重转换](docs/WEIGHTS.md)。

不提供预构建镜像。参考版本、可选 Dockerfile 和环境检查脚本见 [环境说明](docs/ENVIRONMENT.md)。

## 快速开始

```bash
export IMAGE='your-compatible-GB10-image:tag'
# 在镜像中编译 CUDA 内核与独立 QSA 算子
docker run --rm -v "$PWD:/repo" -w /repo --entrypoint bash "$IMAGE" scripts/build_kernels.sh
# 检查依赖与库文件，不加载权重
docker run --rm -v "$PWD:/repo:ro" -w /repo --entrypoint python3 "$IMAGE" scripts/check_environment.py
# 先按 docs/WEIGHTS.md 转换目标检查点，再启动
MODEL_DIR=... DFLASH_DIR=... KEY_FILE=... bash scripts/run_docker.sh
```

启动器会检查 GPU 空闲、容器名未被占用，然后为该容器启动内存守卫：启动时需要
至少 110 GiB 可用内存，可用内存低于 20 GiB 或 swap 增长过快时停止该容器。权重只读挂载。

容器内监听 8000 端口，请求需带 `Authorization: Bearer <key>`。接口：`/v1/models`、`/v1/chat/completions`（流式与工具）、`/v1/scheduler`。

### 可选整树投机

默认继续使用 MTP。在启动时选择实验性的 best-first 整树后端：

```bash
SPECULATION=tree MODEL_DIR=... DFLASH_DIR=... KEY_FILE=... bash scripts/run_docker.sh
```

下次启动设为 `SPECULATION=mtp` 可恢复原后端。直接运行入口时，可设置
`SPARK_SPECULATION=tree` 或传入 `--speculation tree`，同时保留
`SPARK_EXECUTION_MODE=continuous_mtp` 和原模型环境。`/health` 与 `/v1/scheduler`
会显示所选模式。

树模式保留流式、工具、思考控制、成对 prefill 缓存复用和取消流程。多请求使用私有
状态合作式逐路执行，尚无 GPU 验证合批；四路满上下文容量未验收。
详见[实现与验证记录](docs/TREE-VERIFICATION.md)。

## Qwen4-35B-A3B 文本推理

NVIDIA FP4-Local 请用 [GB10 适配与实测](docs/QWEN4-FP4-LOCAL.md) 中的 `w4a16` 路径。它支持独立的 trial25 LoRA、3 步 MTP 和 BF16 DFlash2。下方 Enntity 的 W4A4 参数不适用于 Local。

FP4-Local 可在隔离实例中启用 [批量验证与 CUDA Graph](docs/QWEN4-VERIFY-GRAPH.md)。支持单路自适应 MTP、最多四路短请求合批、按接受前缀提交状态，以及长输入的图外接续。

从 Ember 目录运行，`--model` 指向本地 [Enntity NVFP4](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4/tree/1b897f6298f069b4c738eed6fb00499cdb82ea90)、官方 [FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 或 [BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) 权重目录。三套完整权重约为 45.6、60 和 114 GB，含 N-gram 表。

Enntity 版使用逐专家 GPTQ 校准。参考路径按需解码 NVFP4 专家，分别应用 gate、up、down 的 E4M3 分组缩放和全局缩放，路由专家以 W4A16 计算。MXFP8 注意力和共享专家投影在加载时按每 32 列的 E8M0 缩放转为 BF16。N-gram 表按行从磁盘读取。官方 FP8 专家使用原来的 128×128 分块缩放。

```bash
PYTHONPATH=runtime python3 -m engine.run_qwen4 \
  --model /path/to/Qwen4-35B-A3B-NVFP4 --device cuda \
  --prompt '用一句话介绍 DGX Spark。' --reasoning-effort off \
  --max-tokens 32 --trust-tokenizer-code
```

文本入口使用 PyTorch、safetensors 和官方分词器。分词器已用 Transformers 5.26.0、`tiktoken`、`xgrammar` 核对，`--trust-tokenizer-code` 授权执行本地模型目录中的分词器 Python 文件。已有精确 token ID 时，传入 `--token-ids /path/to/ids.json`，内容为一个整数数组。该入口只需要 PyTorch、NumPy 和 safetensors。

本地验证覆盖缩小版 BF16、FP8 和 NVFP4/MXFP8 检查点的预填充、缓存续算及 EOS，并与 Transformers 同权重对照。

2026-12-08 在 DGX Spark 的 CPU 容器加载了 Enntity 固定版本的全部 40 层。两条短文本测试分别生成 `42` 和 `SPARK`，均正常到达 EOS。18 个权重分片通过上游 SHA-256 核验。这项检查覆盖真实权重的离线文本生成。

### SM121 W4A4 路由专家

用 `--device cuda --expert-backend w4a4` 显式启用 SM121 内核，需要 CuTe DSL 4.7.1。它保留同一份 Enntity 专家的 FP4 编码和各投影缩放，分别量化两次 GEMM 的激活。共享专家和注意力继续使用现有 BF16 路径。默认 `--expert-backend torch` 仍提供 W4A16 参考。

加上 `--native` 后，混合权重中的 MXFP8 投影保持压缩存储并执行原生 MXFP8 GEMM。GDN 和 BF16 稀疏注意力使用 Triton，KV 存储使用写时复制分页。离线入口可用 `--speculation mtp` 启用内置 MTP。

实际 GPU 验收先运行 `python3 tools/verify_qwen4_w4a4.py`。再用 `python3 tools/bench_qwen4_w4a4.py --model <权重目录> --cases <输入文件> --output <新报告路径>` 比较同权重的 W4A16 和 W4A4。输入文件为含 `name`、`prompt_ids` 和 `continuation_ids` 的 JSON 数组。报告分别记录预填充、固定 token 解码、同一续写答案的 NLL 和 top-1 一致率。

### Qwen4 HTTP 服务

将 `MODEL_DIR` 指向含已审查 Qwen4 分词器的 Enntity NVFP4 目录。启动脚本按检查点配置选择 Qwen4 原生运行时。容器镜像需提供与 GB10 兼容的 PyTorch、FlashInfer、Triton、CuTe DSL 4.7.1、Transformers、`tiktoken` 和 `xgrammar`。

```bash
GPU_DEVICE=nvidia.com/gpu=all MODEL_DIR=... KEY_FILE=... bash scripts/run_docker.sh
SPECULATION=tree DFLASH_DIR=... GPU_DEVICE=nvidia.com/gpu=all MODEL_DIR=... KEY_FILE=... bash scripts/run_docker.sh
```

默认使用 Qwen4 自带的 MTP。树模式使用 [RadixArk Qwen4 DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-DFlash2) 的 BF16 drafter。默认目标验证使用标准单 token 解码，DFlash2 沿目标选中的路径验证。HTTP 接口提供文本、SSE、工具调用和思考预算。设置 `QWEN4_CUDA_GRAPHS=1` 可捕获 GDN 解码段。

MTP 可通过 `QWEN4_TARGET_BATCH=1 QWEN4_CUDA_GRAPHS=1` 启用已在 Spark 验收的原生合批和 Graph 重放。MXFP8 投影和 NVFP4 专家共享计算，每路保留独立的注意力、KV 和提交位置。PLE 在验证时保持单 token 的数值边界。四路热态回归测试中，两轮各四个最多 64-token 的输出与逐行模式逐 token 一致，总吞吐由 15.19 提升至 32.66 tok/s。

DGX Spark 实机容量测试同时保留了四份 262,136-token 输入及每路 8-token 输出额度，四路随后均生成正确结果并到达 EOS。该测试直接调用引擎调度，HTTP 并发使用另组请求验收。

## 测试

```bash
bash scripts/test.sh
```

先在兼容环境安装 `requirements-test.txt`；pytest 同时收集 unittest 类和函数测试。多数测试在 CPU 上运行，但需要镜像中的 PyTorch、Triton 和分词器；需要真实分词器的测试读取 `SPARK_TEST_TOKENIZER_DIR`，未设置时跳过。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。第三方代码保留原许可：`engine/vendor/fla/`（Apache-2.0 与 MIT），`moe_upfirst.py`（Apache-2.0，FlashInfer）。本仓库不分发模型权重，权重遵循各自许可。
