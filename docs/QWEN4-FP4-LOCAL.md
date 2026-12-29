# Qwen4-35B-A3B FP4-Local 在 Ember 上的文本推理

2026-12-29，DGX Spark GB10，实验性。本文记录最初的逐行验证基线。后续实现、同题 HTTP 结果和适用范围见 [批量验证与 CUDA Graph](QWEN4-VERIFY-GRAPH.md)。保留已运行的 vLLM 服务，以下命令供独立测试环境使用。

## 使用方法

从 Ember 根目录运行。环境需要 GB10 兼容的 PyTorch、Triton、FlashInfer、Transformers、safetensors 和模型分词器依赖。将已审查的 [NVIDIA 模型](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local/tree/fffdb878884da620f04712f9f7c787ef8c5cd546) 挂到 `/model:ro`，可选 [trial25](https://huggingface.co/caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora/tree/e5dba95101ccc0cf220204e97fb6a7a4fd849e3b) 的 PEFT 目录挂到 `/adapter:ro`。所有缓存使用单独的可写目录。

```bash
export PYTHONPATH=runtime
export SPARK_VERIFY_ROWS=8
python3 -m engine.run_qwen4 --model /model --device cuda \
  --expert-backend w4a16 --native --cuda-graphs \
  --adapter /adapter --trust-tokenizer-code \
  --prompt '用一句话解释海洋环流。' --max-tokens 64
```

- 去掉 `--adapter /adapter` 即为原版。每个实例固定一个适配器，在首次生成前挂载，换适配器须重建实例和前缀缓存。仅支持注意力输出和共享专家下投影这三类 PEFT A/B 对，拒绝其他模块和不支持的缩放方式。
- 传入 `--speculation mtp --draft-tokens 3` 可验证内置草稿。每轮最多验证 4 行，包含锚点。使用 3 步时须在导入运行时前设置 `SPARK_VERIFY_ROWS` 至少为 4。
- 使用外置草稿时，把对应 BF16 目录挂到 `/draft:ro` 并传入 `--speculation dflash --dflash-dir /draft --draft-tokens 3`。使用 `SPARK_DFLASH_GRAPH=0` 可复现实测的非图草稿。外置模型使用 8 个位置，在本次对照中只验证前 3 个候选。
- `--trust-tokenizer-code` 会执行本地分词器代码。若已有确切输入 ID，可用 `--token-ids ids.json` 代替 `--prompt`，并去掉该授权参数。
- 私有服务沿用 `scripts/run_docker.sh` 的镜像、模型、鉴权、内存保护和新容器名要求。使用 `QWEN4_LORA_DIR` 指向 PEFT 目录，默认模型名变为 `qwen4-35b-a3b-heretic`。设 `QWEN4_GREEDY=1 QWEN4_CUDA_GRAPHS=1 ACTIVE=2` 选择普通解码。设 `QWEN4_GREEDY=0 QWEN4_CUDA_GRAPHS=1 QWEN4_DRAFT_TOKENS=3` 选择 MTP。测试普通解码或纯 MTP 时请清空 `DFLASH_DIR`。若需要 DFlash2 参与连续调度，提供本地 `DFLASH_DIR` 后由既有策略择机使用。该调度策略与离线固定草稿对照分开验收。
- 服务按每请求 262,144 和总计 1,048,576 个 token 配置。普通解码上限两路，MTP 上限四路。未做满容量证明。新路径针对纯文本，未移植视觉编码器。

## 权重和状态

主模型和 MTP 路由专家读取原始 E2M1 字节、每 16 列 E4M3 分组缩放和各自的 FP32 全局缩放，采用 BF16 激活。gate 和 up 的全局缩放分别应用。PLE 成对映射每片权重与缩放，按查询行解码。原生模式的大投影使用 MXFP8，GDN 的小投影、QSA 索引投影和输出头在内存里按 E8M0 解码为 BF16。输出头分块展开。无需合并 LoRA、替换分片或写回任何权重。PEFT 残差执行在注意力输出或共享专家门控之前，34 个有效投影参与计算。

DFlash2 使用层 19、23、27、31、35 的已完成残差，重建下一层的注意力输入。默认 `hc_mix`，兼容 `block_input` 名称，可在隔离测试中用 `SPARK_QWEN4_DFLASH_AUX=hc_mean` 对照。草稿只提议，提交时仅记录目标接受的前缀和对应的历史。完整服务保持逐行验证。批量验证的独立实验仍需更广的数值与状态测试。

## 离线复测

为不同草稿指定不同只读挂载点。`--output` 要求使用新文件。工具以相同的三道中文及 Python 题比较输出 ID，记录每种模式首 token 时间、解码速度、接受数和提议数。

```bash
PYTHONPATH=runtime SPARK_VERIFY_ROWS=8 SPARK_DFLASH_GRAPH=0 \
python3 tools/bench_qwen4_local.py --model /model --adapter /adapter \
  --trust-tokenizer-code --depth 3 --tokens 48 --repeat 1 \
  --dflash /radix --dflash /incoai --dflash /dari-ai --output /out/results.jsonl
```

对照的三个草稿分别是 [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、[incoai 长上下文版](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)、[dari-ai Agent 版](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)。当前未找到可核对的同底座 DSpark 权重。Qwen3 系列草稿不能据参数量相似直接替换。

## 2026-12-29 初次适配实测

在同一台 GB10 上分时测试，网络隔离的 Ember 容器挂载原始 NVIDIA 全部 9 个分片，未借用 vLLM 服务的输出头覆盖分片。在线 vLLM 保留原来的输出头覆盖和 3 步 MTP。所有下表测试均挂载 trial25，关闭思考，温度 0。速度按各题首 token 后的总生成量除以相应总耗时计算。

### HTTP 流式对照

每题输出 128 tokens，各测一次。首个非空文本块至最后一个非空文本块之间的速率估计，单位 tokens/s。相同题目的输入 token 数分别为 44、48、48。Ember 在容器内走回环，vLLM 在宿主机走原 本机 端口。文本不完全相同，保留请求级指标，不能用作同输出加速结论。

| 模式 | 海洋环流 | Python | 公共交通 | 合计 |
|---|---:|---:|---:|---:|
| Ember 普通 | 32.79 | 32.52 | 32.87 | 32.73 |
| Ember MTP 3 | 14.17 | 17.88 | 15.39 | 15.67 |
| vLLM MTP 3 | 39.02 | 55.52 | 44.40 | 45.34 |

两种 Ember 模式均验证了无认证拒绝、模型名、短请求、SSE 结束与 usage、两条并发请求的独立答案、工具调用 JSON 和重复前缀。工具只解析参数，没有执行外部调用。2,235 token 的重复输入第二次命中 2,048 tokens，普通模式 5.509 → 0.458 秒，MTP 4.745 → 0.507 秒。该数字是两次特定请求的总时间。

### Ember 内部逐 token 对照

三题各 48 tokens，单路，同一目标模型。每轮最多 3 个草稿，完整词表，未开启草稿 CUDA Graph。表中接受数含末轮的截断。短样本不能外推至长上下文或多轮 Agent。

| 模式 | 综合生成速度 (tokens/s) | 接受 / 提议 | 与普通模式逐 ID 一致 |
|---|---:|---:|---:|
| 普通贪心 | 34.87 | — | 基准 |
| MTP 3 | 16.83 | 78 / 177 | 144 / 144 |
| RadixArk | 16.80 | 73 / 196 | 144 / 144 |
| incoai | 17.40 | 75 / 190 | 144 / 144 |
| dari-ai Agent | 16.60 | 72 / 199 | 144 / 144 |

本轮瓶颈在验证方式。逐行验证会完整执行每个候选位置，拒绝后的多余位置也已计算。MTP 及 DFlash2 都增加了草稿成本。测试中，独立诊断的批量 MTP 首轮在两题第 10 和第 39 个 token 发生分歧。LoRA 两次投影对小批次按行执行后，同一组三题均一致，速度 16.11 tokens/s。更广的序列、状态、并发和长上下文对照尚未完成，FP4-Local HTTP 入口继续禁用实验批量目标验证。没有发布 Ember 或替换现有服务。
