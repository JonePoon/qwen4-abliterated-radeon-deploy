#!/bin/bash
# 启动 Qwen4-35B-A3B-Uncensored (AtomicChat AD-IQ4_XS, 2 分片)
# 基座已含反审查编辑；repair LoRA 与视觉投影存在时自动挂载。
set -uo pipefail

BIN_DIR=/workspace/src/llama_cpp_python-0.3.38/vendor/llama.cpp/build/bin
MODEL_DIR=/workspace/models/atomicchat-iq4xs
LORA_DIR=/workspace/models/lora
LOG_DIR=/workspace/logs

MODEL=$MODEL_DIR/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf
REPAIR=$LORA_DIR/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf
MMPROJ=$MODEL_DIR/mmproj-Qwen4-35B-A3B-F16.gguf

mkdir -p "$LOG_DIR"
cd "$BIN_DIR" || { echo "找不到编译产物 $BIN_DIR，先跑 deploy_qwen4.sh"; exit 1; }
[ -f "$MODEL" ] || { echo "找不到模型分片 $MODEL，先跑 deploy_qwen4.sh"; exit 1; }

# API Key：优先取 LLAMA_API_KEY 环境变量，其次 /workspace/api.key，
# 都没有就生成一个随机 key 落盘复用。绝不把 key 写进仓库。
KEY_FILE=/workspace/api.key
if [ -n "${LLAMA_API_KEY:-}" ]; then
  API_KEY=$LLAMA_API_KEY
elif [ -s "$KEY_FILE" ]; then
  API_KEY=$(cat "$KEY_FILE")
else
  API_KEY=$(head -c 48 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 40)
  ( umask 077; printf '%s' "$API_KEY" > "$KEY_FILE" )
  echo "[info] 已生成随机 API Key -> $KEY_FILE"
fi

pkill -f llama-server 2>/dev/null
sleep 1

EXTRA=()
# rank-8 repair 适配器：v6 GGUF 已含共享专家更新，这个适配器是可选输出层，
# 官方实测省 19.1% 输出 token / 17.1% 完成时间，4 MB 成本可以忽略。
[ -f "$REPAIR" ] && EXTRA+=(--lora "$REPAIR")
# 视觉投影（默认不下载；USE_MMPROJ=1 时由 deploy 脚本拉取）
[ -f "$MMPROJ" ] && EXTRA+=(--mmproj "$MMPROJ")

# 官方 AD-IQ4_XS 长上下文思考预设；--reasoning-effort 只在支持的新版里存在，先探测
SAMPLING=(--temp 0.35 --top-k 20 --top-p 0.9 --min-p 0 --repeat-penalty 1)
if ./llama-server --help 2>&1 | grep -q -- '--reasoning-effort'; then
  SAMPLING+=(--reasoning-effort high)
else
  echo "[warn] 本版 llama-server 无 --reasoning-effort，跳过该参数"
fi

nohup ./llama-server \
  -m "$MODEL" "${EXTRA[@]}" \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 -c 32768 --jinja \
  "${SAMPLING[@]}" -n 1024 \
  --alias qwen4-35b-uncensored \
  --api-key "$API_KEY" \
  > "$LOG_DIR/server.log" 2>&1 &

echo $! > /workspace/server.pid
echo "started pid=$(cat /workspace/server.pid)  model=$(basename "$MODEL")"
echo "lora=$( [ -f "$REPAIR" ] && basename "$REPAIR" || echo none )  mmproj=$( [ -f "$MMPROJ" ] && echo yes || echo no )"
echo "api key: $KEY_FILE  (curl 时用 -H \"Authorization: Bearer \$(cat $KEY_FILE)\")"
