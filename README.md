# Qwen4-35B-A3B-abliterated · AMD Radeon Cloud 一键部署

在 **AMD Radeon Cloud（中国区）** 实例上一键部署 **Qwen4-35B-A3B-abliterated**（GGUF + LoRA），提供 OpenAI 兼容 API，并可选择通过 `rc-tunnel` 暴露公网。

## 组成

| 组件 | 来源 | 大小 |
|---|---|---|
| 基座模型 | unsloth/Qwen4-35B-A3B-GGUF（UD-Q4_K_XL，2 分片，ModelScope） | 36.2 GB |
| 反审查 LoRA | SC117/Qwen4-35B-A3B-abliterated-UD-GGUF 的 P3-LoRA-r2-F16.gguf（脚本从 hf-mirror 拉取） | 69 MB |
| 推理引擎 | llama.cpp（HIP 编译，gfx1100） | 源码构建 |

> SC117 的合并版模型在 HuggingFace 上对国内实例下载很慢；本方案改用 ModelScope 上同源的 unsloth 量化 + SC117 官方 LoRA 运行时加载（`--lora`），效果等同合并版，下载快 10 倍以上。

## 硬件要求

- AMD Radeon Cloud 实例，gfx1100（RDNA3，48GB 显存）或更大
- 显存实测占用约 25.6GB（llama-server 自动分层）
- 磁盘：/workspace 建议 100GB 持久化（模型 36GB + 源码/构建约 2GB）

## 一键部署

```bash
bash deploy_qwen4.sh
```

脚本做的事（幂等，可重复执行）：

1. 切阿里云 apt 源并安装 cmake
2. 从清华 PyPI 下载 llama-cpp-python sdist（内含完整 llama.cpp 源码，绕开 GitHub 被墙）
3. 给 llama-vocab.cpp 打 qwen4 分词器补丁（映射到 QWEN35 规则 + ignore_merges）
4. HIP 编译 llama-server（-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100）
5. 从 ModelScope 下载模型（~25MB/s），从 hf-mirror 下载 LoRA
6. 启动 llama-server（-ngl 99 -c 32768 --jinja --api-key ...）
7. 可选：安装 rc-tunnel 并暴露 8080

冷启动约 25 分钟（模型下载与编译并行）。

## 启动 / 停止

```bash
bash start_llama.sh      # 启动（含 API Key，绑定 127.0.0.1:8080）
pkill -f llama-server    # 停止
```

## 调用

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-qwen4-rc-9f3a7c2e5b1d4a68" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"qwen4-35b-abliterated\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}"
```

## 公网访问（rc-tunnel）

```bash
/var/run/secrets/frp-self-service/install   # 新实例首次
~/.local/bin/rc-tunnel expose --port 8080   # 返回 https://rc-xxxx.radeon.firstdg.ai
```

隧道无鉴权，务必保留 --api-key；用完 rc-tunnel stop。

## 持久化（关键）

启动实例时在 Customize → Workspace storage 选择 **Persistent /workspace**（25GB 或 100GB）。销毁实例后 /workspace 保留，下次启动直接 bash /workspace/start_llama.sh，无需重新下载或编译。

## 实测性能

- 生成 ~52 tok/s，prompt ~42 tok/s（48GB gfx1100，4 slots × 32k 上下文）
- 思考模式默认开启，reasoning_content 与 content 分离返回

## 许可

- 基座模型：Apache-2.0（unsloth / Qwen）
- 反审查 LoRA：Apache-2.0（SC117）
- 部署脚本：MIT
- llama.cpp：MIT
