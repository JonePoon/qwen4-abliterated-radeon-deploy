#!/bin/bash
# 启动 Qwen4-35B-A3B-Uncensored (AtomicChat AD-IQ4_XS, 2 分片)
# 基座已含反审查编辑；repair LoRA 与视觉投影存在时自动挂载。
#
# 加速相关环境变量（都有默认值，按需覆盖）:
#   SPEC_TYPE=draft-mtp   投机解码类型。draft-mtp 用模型自带的 blk.40.nextn.* 层做草稿
#                         （本 GGUF 实测含 6 个 nextn 张量，无需额外 draft 文件）。
#                         其他可选: none / ngram-simple / ngram-mod / draft-dflash / draft-eagle3
#   LOAD_NEXTN=1          加载 MTP/NextN 层，draft-mtp 的前置条件
#   CTX=262144            上下文长度，默认 256K（f16 KV 下约 43 GB，48 GB 卡也放得下）。
#                         要更长：KV_TYPE=q8_0 可到 1M；要更稳：CTX=131072
#   NP=1                  并行 slot 数。1 = 单会话独占全部 CTX；设 >1 会平分上下文池
#   NGL=99                卸载到 GPU 的层数
#   BATCH=2048            prompt 批大小，影响 prefill 速度
#   FLASH_ATTN=on         on / off / auto
#   KV_TYPE=f16           KV cache 精度: f16 / q8_0 / q4_0。跑长上下文必须降，
#                         1M 上下文下 f16 要 ~23.6 GB，q8_0 只要 ~12.6 GB
set -uo pipefail

BIN_DIR=/workspace/src/llama_cpp_python-0.3.38/vendor/llama.cpp/build/bin
MODEL_DIR=/workspace/models/atomicchat-iq4xs
LORA_DIR=/workspace/models/lora
LOG_DIR=/workspace/logs
LOG=$LOG_DIR/server.log

MODEL=$MODEL_DIR/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf
REPAIR=$LORA_DIR/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf
MMPROJ=$MODEL_DIR/mmproj-Qwen4-35B-A3B-F16.gguf

SPEC_TYPE=${SPEC_TYPE:-draft-mtp}
LOAD_NEXTN=${LOAD_NEXTN:-1}
CTX=${CTX:-262144}
NP=${NP:-1}
NGL=${NGL:-99}
BATCH=${BATCH:-2048}
FLASH_ATTN=${FLASH_ATTN:-on}
KV_TYPE=${KV_TYPE:-f16}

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

# 官方 AD-IQ4_XS 长上下文思考预设；--reasoning-effort 只在支持的新版里存在，先探测
SAMPLING=(--temp 0.35 --top-k 20 --top-p 0.9 --min-p 0 --repeat-penalty 1)
if ./llama-server --help 2>&1 | grep -q -- '--reasoning-effort'; then
  SAMPLING+=(--reasoning-effort high)
else
  echo "[warn] 本版 llama-server 无 --reasoning-effort，跳过该参数"
fi
HAS_SPEC=$(./llama-server --help 2>&1 | grep -c -- '--spec-type' || true)

# ---------- 启动前显存预算 + 自动降级 ----------
# Qwen4 是混合线性注意力：只有每 4 层里的 1 层是 full attention，需要有随长度增长的 KV。
# 每 token 每 full-attn 层 KV 值 = head_count_kv(2) × (key_length 256 + value_length 256) = 1024
FULL_LAYERS=10          # block_count 41 / full_attention_interval 4 = 10 层主干
[ "$LOAD_NEXTN" = "1" ] && FULL_LAYERS=11   # nextn 层自己也要一份 KV

kv_bytes() {   # 用当前 KV_TYPE / CTX 算 KV 字节数
  local bpt
  case "$KV_TYPE" in
    q8_0) bpt=1088 ;;   # 1024 值 × 34/32（32 值一块 34 字节）
    q4_0) bpt=576  ;;   # 1024 值 × 18/32
    *)    bpt=2048 ;;   # f16: 1024 值 × 2 字节
  esac
  echo $(( FULL_LAYERS * bpt * CTX ))
}
tot_gb() {   # 权重 + KV + buffer 的粗估总量
  awk -v w="$W_BYTES" -v k="$(kv_bytes)" 'BEGIN{printf "%.2f", (w+k)/1e9 + 2.0}'
}

W_BYTES=$(find "$MODEL_DIR" -maxdepth 1 -name 'Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-*.gguf' \
          -printf '%s\n' 2>/dev/null | awk '{s+=$1} END{print s+0}')
[ "${W_BYTES:-0}" -eq 0 ] && W_BYTES=$((22629933344 + 12800286912))
VRAM_B=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Memory/{print $NF; exit}')
[ -z "${VRAM_B:-}" ] && VRAM_B=0

# 读得到真实显存就自动挑一个装得下的 KV 精度，避免开到一半 OOM
if [ "$VRAM_B" -gt 0 ]; then
  VRAM_GB=$(awk -v v="$VRAM_B" 'BEGIN{printf "%.2f", v/1e9}')
  while :; do
    TOT_GB=$(tot_gb)
    if awk -v t="$TOT_GB" -v v="$VRAM_GB" 'BEGIN{exit !(t <= v*0.95)}'; then break; fi
    case "$KV_TYPE" in
      f16)  echo "[warn] f16 KV 装不下（${TOT_GB} GB > ${VRAM_GB} GB 的 95%），自动降级到 q8_0"; KV_TYPE=q8_0 ;;
      q8_0) echo "[warn] q8_0 KV 仍装不下（${TOT_GB} GB），自动降级到 q4_0"; KV_TYPE=q4_0 ;;
      *)
        echo "[error] 连 q4_0 都装不下（${TOT_GB} GB > ${VRAM_GB} GB），把 CTX 降到 $((CTX / 2)) 再试"
        break ;;
    esac
  done
fi

KV_BYTES=$(kv_bytes)
awk -v w="$W_BYTES" -v k="$KV_BYTES" -v c="$CTX" -v l="$FULL_LAYERS" -v t="$KV_TYPE" -v v="$VRAM_B" 'BEGIN{
  wg=w/1e9; kg=k/1e9; tot=wg+kg+2.0;
  printf "[budget] 权重 %.1f GB + KV %.1f GB (%s, %d full-attn 层, ctx %d) + buffer ~2.0 GB ≈ %.1f GB\n", wg,kg,t,l,c,tot;
  if (v>0) {
    vg=v/1e9;
    if (tot > vg*0.95) printf "[budget] 显存 %.0f GB -> 装不下\n", vg;
    else               printf "[budget] 显存 %.0f GB -> 余 %.1f GB\n", vg, vg-tot;
  } else {
    printf "[budget] 读不到 rocm-smi 显存，跳过自动判定\n";
  }
}'
# -c 是总上下文池，-np 个 slot 平分；要单会话吃满就得 NP=1
if [ "$NP" -gt 1 ] && [ "$CTX" -gt 131072 ]; then
  echo "[warn] -c $CTX 是总池，-np $NP 时每个 slot 只有 $((CTX / NP))；单会话要满额请用 NP=1"
fi

build_args() {
  ARGS=(-m "$MODEL")
  # rank-8 repair 适配器：v6 GGUF 已含共享专家更新，这个适配器是可选输出层，
  # 官方实测省 19.1% 输出 token / 17.1% 完成时间，4 MB 成本可以忽略。
  [ -f "$REPAIR" ] && ARGS+=(--lora "$REPAIR")
  # 视觉投影（默认不下载；USE_MMPROJ=1 时由 deploy 脚本拉取）
  [ -f "$MMPROJ" ] && ARGS+=(--mmproj "$MMPROJ")
  ARGS+=(--host 127.0.0.1 --port 8080 -ngl "$NGL" -c "$CTX" -np "$NP" -b "$BATCH" --jinja)
  # 长上下文靠 KV 量化压显存；f16 是 llama.cpp 默认值，不用显式传
  [ "$KV_TYPE" != "f16" ] && ARGS+=(-ctk "$KV_TYPE" -ctv "$KV_TYPE")
  ARGS+=("${SAMPLING[@]}" -n 1024 --alias qwen4-35b-uncensored --api-key "$API_KEY")
  [ "$FLASH_ATTN" != "off" ] && ARGS+=(-fa "$FLASH_ATTN")
  # MTP：--nextn 让 blk.40.nextn.* 真正加载，--spec-type draft-mtp 让投机引擎去用它
  [ "$LOAD_NEXTN" = "1" ] && ARGS+=(--nextn)
  [ "$SPEC_TYPE" != "none" ] && [ "$HAS_SPEC" != "0" ] && ARGS+=(--spec-type "$SPEC_TYPE")
}

start_server() {
  nohup ./llama-server "${ARGS[@]}" > "$LOG" 2>&1 &
  echo $! > /workspace/server.pid
}

wait_health() {
  local pid=$1 i
  for i in $(seq 1 120); do
    kill -0 "$pid" 2>/dev/null || return 2
    curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
    sleep 2
  done
  return 1
}

pkill -f llama-server 2>/dev/null
sleep 1

build_args
start_server
PID=$(cat /workspace/server.pid)
echo "[info] 启动中 pid=$PID spec=$SPEC_TYPE nextn=$LOAD_NEXTN ctx=$CTX np=$NP"
wait_health "$PID"; RC=$?

if [ "$RC" -ne 0 ]; then
  echo "[warn] 首次启动未就绪 (rc=$RC)，去掉投机参数重试一次（日志见 $LOG）"
  pkill -f llama-server 2>/dev/null
  sleep 2
  SPEC_TYPE=none
  LOAD_NEXTN=0
  build_args
  start_server
  PID=$(cat /workspace/server.pid)
  wait_health "$PID"; RC=$?
  [ "$RC" -eq 0 ] && echo "[info] 已回退到无投机模式" || echo "[error] 回退后仍未就绪，检查 $LOG"
fi

echo "--- 投机/加速状态（日志摘要） ---"
grep -iE "speculative|spec-type|mtp|nextn|draft|flash.?attn|offload" "$LOG" | tail -8
echo "--- 汇总 ---"
echo "model=$(basename "$MODEL")  lora=$( [ -f "$REPAIR" ] && basename "$REPAIR" || echo none )  mmproj=$( [ -f "$MMPROJ" ] && echo yes || echo no )"
echo "spec=$SPEC_TYPE  nextn=$LOAD_NEXTN  ctx=$CTX  np=$NP  batch=$BATCH  fa=$FLASH_ATTN  kv=$KV_TYPE"
echo "api key: $KEY_FILE  (curl 时用 -H \"Authorization: Bearer \$(cat $KEY_FILE)\")"
echo
echo "测速建议："
echo "  1) 单流 decode:  curl -s ... -d '{\"model\":\"qwen4-35b-uncensored\",\"max_tokens\":512,\"messages\":[...]}' 看 timings.predicted_per_second"
echo "  2) 聚合吞吐:     NP 个并发请求同时打，看总 tok/s"
echo "  3) prefill:      发一个 8k token 的长 prompt，看 timings.prompt_per_second"
