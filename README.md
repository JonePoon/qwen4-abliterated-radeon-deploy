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
