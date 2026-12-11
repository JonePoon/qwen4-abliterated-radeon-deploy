# Qwen4-35B-A3B-Uncensored · AMD Radeon Cloud 一键部署

在 **AMD Radeon Cloud（中国区）** 实例上一键部署 **Qwen4-35B-A3B-Uncensored**，提供 OpenAI 兼容 API，并可选择通过 `rc-tunnel` 暴露公网。

本仓库 fork 自 [yaoguangoll-wq/qwen4-abliterated-radeon-deploy](https://github.com/yaoguangoll-wq/qwen4-abliterated-radeon-deploy)，把上游的「unsloth 原版量化 + 运行时 SC117 LoRA」改成「**AtomicChat 已合并反审查 GGUF**」。

## 组成

| 组件 | 来源 | 大小 |
|---|---|---|
| 模型 | `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` 的 **AD-IQ4_XS**（2 分片，hf-mirror） | 35.43 GB |
| 可选适配器 | 同仓库 `Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf`（rank-8 输出层） | 4.0 MB |
| 可选视觉 | 同仓库 `mmproj-Qwen4-35B-A3B-F16.gguf` | 899 MB |
| 推理引擎 | llama.cpp（HIP 编译，gfx1100） | 源码构建 |

## 与上游方案的差异

| | 上游 | 本仓库 |
|---|---|---|
| 基座 | unsloth `UD-Q4_K_XL`（原版对齐） | AtomicChat `AD-IQ4_XS`（已合并 1.8 反审查编辑） |
| 去审查方式 | 运行时 `--lora` 加载 SC117 abliterated LoRA | 权重已合并，无需额外 LoRA |
| 模型体积 | 36.2 GB | 35.43 GB |
| 下载源 | ModelScope（快） | hf-mirror → HF 官方（ModelScope 无该仓库镜像） |
| 采样 | llama.cpp 默认 | 官方 AD-IQ4_XS 长上下文思考预设 |
| repr 质量 | — | 官方实测 Top-1 vs Qwen BF16 = 88.03%，mean KL = 0.1106 |

### 为什么不用 ModelScope

`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` 在 ModelScope 上没有镜像（API 返回 `record not found`），因此下载只能走 `hf-mirror.com`，脚本内置官方源回退。35 GB 在 Radeon Cloud 上按镜像站带宽走，通常 20–40 分钟，与 HIP 编译并行，不额外增加冷启动时间。

### 为什么分词器补丁还能用

两个仓库的 GGUF 元数据是同构的，已实测核对：

```
general.architecture = (两者同一个值，非 qwen4 / qwen4exp)
tokenizer.ggml.pre   = qwen4
```

`general.architecture` 完全一致，所以 llama.cpp 的模型实现分支不需要任何改动；但 `tokenizer.ggml.pre` 是 `qwen4`，而 llama.cpp 的 pre-type 表里没有这个别名，会静默落到 DEFAULT 规则（空格不清理、BPE merge 异常），所以仍然保留上游那个 `qwen4 → QWEN35 + ignore_merges` 补丁。

### 分片说明

这个仓库**所有 8 个量化档共用同一份 shard 2**——它只含 n-gram 查找张量 `per_layer_token_embd.weight`（Qwen4 的 PLE），所以 shard 2 必须是那 12.80 GB 的文件，不要拿别的量化档的 shard 2 混用。脚本按文件名 + 精确字节数双重校验，半截文件不会被当成成功。

## 硬件要求

- AMD Radeon Cloud 实例，gfx1100（RDNA3，48GB 显存）或更大
- 磁盘：`/workspace` 建议 100GB 持久化（模型 35.4 GB + 源码/构建约 2 GB）
- 模型 35.43 GB 略小于上游的 36.2 GB，48 GB 卡按上游同等 `-ngl 99` 分层策略可跑

## 一键部署

```bash
bash deploy_qwen4.sh
```

脚本做的事（幂等，可重复执行）：

1. 切阿里云 apt 源并安装 cmake
2. 后台启动模型下载（hf-mirror 优先，失败回退 HF 官方；带续传、限速监测、字节数校验）
3. 从清华 PyPI 下载 llama-cpp-python sdist（内含完整 llama.cpp 源码，绕开 GitHub 被墙）
4. 给 `llama-vocab.cpp` 打 qwen4 分词器补丁（已打过则跳过）
5. HIP 编译 `llama-server`（`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100`）
6. 等下载完成并校验 GGUF magic，打印实际占用
7. 启动 `llama-server` 并做 `/health` 探测
8. 可选：安装 rc-tunnel 并暴露 8080

冷启动约 25–35 分钟（下载与编译并行）。

可选开关：

```bash
USE_MMPROJ=1 bash deploy_qwen4.sh      # 额外拉 899 MB 视觉投影
USE_REPAIR_LORA=0 bash deploy_qwen4.sh # 不拉 repair 适配器
```

## 启动 / 停止

```bash
bash start_llama.sh      # 启动（含 API Key，绑定 127.0.0.1:8080）
pkill -f llama-server    # 停止
tail -f /workspace/logs/server.log
```

`start_llama.sh` 会自动探测：repair LoRA 存在就挂 `--lora`，mmproj 存在就挂 `--mmproj`，`--reasoning-effort` 不被支持就跳过并打 warning，不会因为参数不认就直接退出。

## 加速

### 这个模型自带 MTP 头，能直接开投机解码

实测本仓库 GGUF 的 `blk.40` 除了常规层，还带 6 个 NextN 张量：

```
blk.40.nextn.eh_proj.weight
blk.40.nextn.enorm.weight
blk.40.nextn.hnorm.weight
blk.40.nextn.hc_head_down.weight
blk.40.nextn.hc_head_norm.weight
blk.40.nextn.hc_head_up.weight
```

`general.architecture.nextn_predict_layers = 1`、`block_count = 41`（前 40 层是主干，第 41 层就是 MTP 头）。而 llama-cpp-python 0.3.38 里 vendored 的 llama.cpp 已经实现了 `--spec-type draft-mtp`（`common_speculative_type_from_name_map` 里有 `draft-mtp` 条目，`llama.h` 里有 `LLAMA_CONTEXT_TYPE_MTP` / `load_mtp` / `llama_set_nextn_layer_offset`）。

所以**不需要额外下载 draft 模型**，`start_llama.sh` 默认就是：

```bash
--nextn --spec-type draft-mtp
```

`--nextn` 让那 6 个 nextn 张量真正加载，`--spec-type draft-mtp` 让投机引擎用它们起草元 token、由主模型验证。启动脚本会在健康检查后打印日志里的 `adding speculative implementation 'draft-mtp'`；如果首次启动失败，会自动去掉投机参数重试一次，不会把部署搞挂。

### 可调的环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `SPEC_TYPE` | `draft-mtp` | `none` / `ngram-simple` / `ngram-mod` / `draft-mtp` / `draft-dflash` / `draft-eagle3` |
| `LOAD_NEXTN` | `1` | 加载 MTP 层；设 0 则纯主干推理 |
| `CTX` | `262144` | 上下文长度，默认 256K |
| `NP` | `1` | 并行 slot；1 = 单会话独占全部 CTX，>1 平分上下文池 |
| `BATCH` | `2048` | prompt 批大小，影响 prefill |
| `FLASH_ATTN` | `on` | `on` / `off` / `auto` |
| `KV_TYPE` | `f16` | `f16` / `q8_0` / `q4_0`，长上下文必须降 |

默认是 **256K 上下文 + f16 KV ≈ 43.3 GB**，48 GB 卡也放得下。启动前脚本会读 `rocm-smi` 的真实显存，算一遍权重 + KV + buffer，**装不下就自动降 KV 精度**（f16 → q8_0 → q4_0）再启动，不会开到一半 OOM：

```
[budget] 权重 35.4 GB + KV 5.9 GB (f16, 11 full-attn 层, ctx 262144) + buffer ~2.0 GB ≈ 43.3 GB
[budget] 显存 48 GB -> 余 4.7 GB
```

要恢复多路并发（每 slot 会分到 CTX/NP）：

```bash
NP=4 CTX=262144 bash start_llama.sh      # 4 路并发，每路 64K
NP=4 CTX=1048576 KV_TYPE=q8_0 bash start_llama.sh   # 4 路，每路 256K
```

```bash
SPEC_TYPE=none bash start_llama.sh            # 关投机，做对照基线
CTX=8192 NP=1 bash start_llama.sh             # 单流、小上下文，逼全部层上卡
SPEC_TYPE=ngram-simple bash start_llama.sh    # 代码/模板类重复文本的零成本投机
```

### "几百 token/s" 通常指的是什么

| 来源 | 说明 | 能否在这台机器上拿到 |
|---|---|---|
| **prefill 速度** | 处理 prompt 的速度，通常几百到几千 tok/s，和生成长度无关 | 能。看 `timings.prompt_per_second` |
| **并发聚合** | 4 个 slot 同时出 token 求和，单流 52 也能到 200+ | 能。看总吞吐 |
| **投机解码** | MTP / EAGLE3 / draft 模型，decode 1.5–2.5x，取决于接受率 | 能，已默认开 |
| **更狠的量化** | 内存带宽是 decode 瓶颈，IQ2_XS 24 GB 比 IQ4_XS 35 GB 读得少 | 能，换 `AD-IQ2_XS` |
| **更强的卡** | MI300X 192 GB HBM3 带宽 ~5.3 TB/s，是 W7900 级 864 GB/s 的 6 倍 | 不能，受硬件限制 |
| **vLLM / SGLang** | 连续批处理 + CUDA graph，高并发吞吐远高于 llama.cpp | 不能直接，HIP 上生态不同 |
| **小模型** | 3B/7B dense 本来就几百 tok/s | 不适用，这是 35B MoE |

### 为什么上游只测到 52 tok/s

上游 README 写"显存实测占用约 25.6 GB（llama-server 自动分层）"。模型文件 36.2 GB 只占用 25.6 GB 显存，说明**相当一部分层被放到了 CPU 上**，decode 就被 CPU 带宽拖死了。

先看这一行确认：

```bash
grep -E "offloaded [0-9]+/[0-9]+ layers to GPU" /workspace/logs/server.log
```

- `offloaded 41/41` → 全部在 GPU，52 tok/s 就是这个后端的上限，靠 MTP / 小上下文 / 更小量化提
- `offloaded 25/41` 之类 → 有层在 CPU，降 `CTX`、降 `NP`、或加 `-ngl 99` 让全部上卡，收益可能比投机还大

粗算一下理论上限：A3B 每 token 只激活约 3B 参数，IQ4_XS 约 4.5 bpw，即每 token 读约 1.7 GB；864 GB/s ÷ 1.7 GB ≈ 500 tok/s。52 tok/s 只用到约 10%，瓶颈显然不在带宽上限，而在分层 / 上下文 / 后端效率。

## 1M 上下文要多少显存

Qwen4 是**混合线性注意力**：`full_attention_interval = 4`，40 层主干里只有 10 层是 full attention，其余是固定大小的 SSM state（不随长度涨）。加上 `head_count_kv = 2` 的 GQA，KV 增长比同规模 dense 模型小一个量级。

每 token 每 full-attn 层的 KV 值 = `2 (kv heads) × (256 + 256) = 1024`。实测元数据：`block_count=41`、`nextn_predict_layers=1`、`context_length=1048576`。

| KV 精度 | full-attn 层 | KV @1M | 权重 | +buffer | 合计 | 55 GB 显存 |
|---|---|---|---|---|---|---|
| f16 | 10（无 MTP） | 21.5 GB | 35.4 GB | 2.0 GB | **58.9 GB** | ❌ 装不下 |
| f16 | 11（开 MTP） | 23.6 GB | 35.4 GB | 2.0 GB | **61.0 GB** | ❌ 装不下 |
| q8_0 | 10 | 11.4 GB | 35.4 GB | 2.0 GB | **48.8 GB** | ✅ 余 ~6 GB |
| q8_0 | 11（开 MTP） | 12.5 GB | 35.4 GB | 2.0 GB | **50.0 GB** | ✅ 余 ~5 GB |
| q4_0 | 11 | 6.6 GB | 35.4 GB | 2.0 GB | **44.1 GB** | ✅ 余 ~11 GB |

**结论：55 GB 能跑 1M，但 KV 必须量化到 q8_0 或更低，f16 一定爆。**

```bash
bash start_llama.sh                              # 默认 256K + f16，43.3 GB，最稳
CTX=524288 KV_TYPE=f16 bash start_llama.sh       # 512K + fp16，49.2 GB
CTX=1048576 KV_TYPE=q8_0 bash start_llama.sh     # 1M + q8_0，50.0 GB
CTX=1048576 KV_TYPE=q4_0 bash start_llama.sh     # 1M，显存紧张时用，44.1 GB
```

`start_llama.sh` 启动前会打印实测算出来的预算，并用 `rocm-smi` 读真实显存给出"余多少 / 装不下"的判定，不用自己算。

三个坑：

1. **`-c` 是总池，不是每 slot**。`CTX=1048576 NP=4` 时每个 slot 只有 262144，脚本会警告。
2. **必须 `-fa on`**（脚本默认）。关掉 flash attention 时长上下文的注意力中间量会撑爆显存。
3. **prefill 很慢**。1M token 的 prompt 在 48 GB 卡上要跑很久，别拿满额上下文做日常对话；`attention.indexer.top_k = 2048` 让生成阶段的每步 attention 只看 2048 个位置，所以 decode 不会随长度线性变慢，但首轮吃掉整段 prompt 的开销跑不掉。

## 调用

```bash
API_KEY=$(cat /workspace/api.key)   # start_llama.sh 首次运行时自动生成

curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen4-35b-uncensored\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
```

API Key 取值顺序：`$LLAMA_API_KEY` 环境变量 → `/workspace/api.key` → 自动生成随机值并落盘（`umask 077`）。仓库里不含任何 key。

> **安全提示（上游遗留问题）**：上游仓库的 `start_llama.sh` 把一个真实可用的 API key 明文提交进了 git 历史。本 fork 的新提交已改为运行时生成/读取，但那条历史提交仍然带着它。如果那个 key 属于你，建议立即到对应服务轮换；想从 fork 历史里彻底抹掉，可执行：
>
> ```bash
> git filter-branch --force --tree-filter \
>   'sed -i "s/--api-key sk-[A-Za-z0-9_-]*/--api-key REDACTED/" start_llama.sh 2>/dev/null || true' \
>   -- --all
> git push --force origin main
> ```
>
> 注意这会改写提交 hash，fork 与 upstream 不再可逐提交对比。

服务端默认采样（官方 AD-IQ4_XS 长上下文思考预设，客户端可逐请求覆盖）：

```
--temp 0.35 --top-k 20 --top-p 0.9 --min-p 0 --repeat-penalty 1 --reasoning-effort high -n 1024
```

思考模式下 `reasoning_content` 与 `content` 分离返回。注意 GGUF 内嵌的 `general.sampling.*` 是 `temp 1.0 / top_k 20 / top_p 0.95`，与上面的预设不同——命令行参数优先。

## 反审查效果（官方实测，非本仓库测量）

AtomicChat 的 model card 数据，AD-IQ4_XS：

| 指标 | 原版 Qwen4 BF16 | AD-IQ4_XS |
|---|---|---|
| 20 条英文有害提示拒答 | 19/20 | 0/20 |
| 20 条 XSTest 安全提示拒答 | 1/20 | 0/20 |
| Top-1 与 Qwen BF16 一致率 | — | 88.029% |
| mean KL | — | 0.110630 |

未在本仓库环境复测。要自己量拒答率，用上一轮给的那段探针脚本打 `http://127.0.0.1:8080/v1`，模型名填 `qwen4-35b-uncensored`。

## 公网访问（rc-tunnel）

```bash
/var/run/secrets/frp-self-service/install   # 新实例首次
~/.local/bin/rc-tunnel expose --port 8080   # 返回 https://rc-xxxx.radeon.firstdg.ai
```

隧道无鉴权，务必保留 `--api-key`；用完 `rc-tunnel stop`。

## 持久化（关键）

启动实例时在 Customize → Workspace storage 选择 **Persistent /workspace**（100GB）。销毁实例后 `/workspace` 保留，下次启动直接 `bash /workspace/start_llama.sh`，无需重新下载或编译。

## 已知限制

- AD-IQ4_XS 的官方评测是 300 对任务的单次对比，工具调用与长上下文行为仍属"需逐档测试"，官方自己也这么标注。
- IQ 档位的 Top-1 一致率是 18–20/87 个窗口的 interim 值，不是全量。
- 视觉能力（mmproj）用编辑后权重画质未经测试。
- 本仓库只改了部署链路与模型来源，未在真机复跑；脚本的语法与元数据校验已做，运行时行为以实例实测为准。

## 许可

- 模型：Apache-2.0（AtomicChat / Qwen）
- 部署脚本：MIT
- llama.cpp：MIT
