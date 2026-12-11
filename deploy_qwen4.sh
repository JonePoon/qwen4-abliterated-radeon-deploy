#!/bin/bash
# Qwen4-35B-A3B-Uncensored 一键部署 (AMD Radeon Cloud / ROCm gfx1100)
#
# 模型: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF · AD-IQ4_XS (35.43 GB, 2 分片)
#       已合并反审查编辑（README 实测 20 条有害提示 0 拒答 / 20 条 XSTest 0 拒答）
# 引擎: llama.cpp（HIP 编译，gfx1100），OpenAI 兼容 API
# 冷启动约 25-35 分钟（模型下载与编译并行），幂等可重复执行
#
# 可选环境变量:
#   USE_REPAIR_LORA=1  额外加载 rank-8 repair 适配器（4.0 MB，实测省 19% 输出 token），默认开
#   USE_MMPROJ=0       加载视觉投影（899 MB），默认关
set -euo pipefail

WORK=/workspace
MODEL_DIR=$WORK/models/atomicchat-iq4xs
LORA_DIR=$WORK/models/lora
LOG_DIR=$WORK/logs
SRC_DIR=$WORK/src
V=$SRC_DIR/llama_cpp_python-0.3.38/vendor/llama.cpp

# --- 分片文件名与精确字节数（用于下载完整性校验，避免半截文件被当成成功）---
M1=Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf
S1=22629933344
M2=Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00002-of-00002.gguf
S2=12800286912
REPAIR=Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf
S_REPAIR=4006208
MMPROJ=mmproj-Qwen4-35B-A3B-F16.gguf
S_MMPROJ=899283104

REPO=AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
# 国内实例优先 hf-mirror，失败回退官方源
MIRRORS="https://hf-mirror.com/$REPO/resolve/main https://huggingface.co/$REPO/resolve/main"

USE_REPAIR_LORA=${USE_REPAIR_LORA:-1}
USE_MMPROJ=${USE_MMPROJ:-0}

mkdir -p "$MODEL_DIR" "$LORA_DIR" "$LOG_DIR"

# fetch <远程文件名> <本地目标> <精确字节数>；带续传、镜像回退、大小校验
fetch() {
  local name="$1" out="$2" want="$3" base
  if [ -f "$out" ] && [ "$(stat -c %s "$out")" -eq "$want" ]; then
    echo "  [skip] $name ($want B 已完整)"
    return 0
  fi
  for base in $MIRRORS; do
    echo "  [get ] $name  <- $base"
    if curl -fL -C - --retry 5 --retry-delay 3 --connect-timeout 20 \
            --speed-time 120 --speed-limit 10240 \
            -o "$out" "$base/$name"; then
      if [ "$(stat -c %s "$out")" -eq "$want" ]; then
        echo "  [ok  ] $name"
        return 0
      fi
      echo "  [warn] $name 大小 $(stat -c %s "$out") != $want，换源重试"
    else
      echo "  [fail] $base"
    fi
    rm -f "$out"
  done
  return 1
}

echo "== 1/7 依赖 =="
if ! command -v cmake >/dev/null 2>&1; then
  sed -i "s|http://archive.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g" /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true
  apt-get update -qq && apt-get install -y -qq cmake
fi

echo "== 2/7 启动模型下载（后台，与编译并行） =="
download_model() {
  fetch "$M1" "$MODEL_DIR/$M1" "$S1"
  # shard 2 只含 n-gram 查找张量 per_layer_token_embd.weight，8 个量化档共用同一份
  fetch "$M2" "$MODEL_DIR/$M2" "$S2"
  if [ "$USE_REPAIR_LORA" = "1" ]; then
    fetch "$REPAIR" "$LORA_DIR/$REPAIR" "$S_REPAIR" || echo "  [warn] repair LoRA 下载失败，将不带适配器启动"
  fi
  if [ "$USE_MMPROJ" = "1" ]; then
    fetch "$MMPROJ" "$MODEL_DIR/$MMPROJ" "$S_MMPROJ" || echo "  [warn] mmproj 下载失败，将不带视觉启动"
  fi
  # 确认不是 HTML 错误页伪装成模型
  if [ "$(head -c 4 "$MODEL_DIR/$M1")" != "GGUF" ]; then
    echo "MODEL_BAD" > "$WORK/models/.dl_state"
    return 1
  fi
  echo "MODEL_DONE" > "$WORK/models/.dl_state"
}

rm -f "$WORK/models/.dl_state"
download_model > "$LOG_DIR/dl.log" 2>&1 &
DL_PID=$!

echo "== 3/7 源码 =="
if [ ! -f "$V/CMakeLists.txt" ]; then
  mkdir -p "$SRC_DIR" && cd "$SRC_DIR"
  python3 - <<'PYEOF'
import urllib.request, re, tarfile
html = urllib.request.urlopen("https://pypi.tuna.tsinghua.edu.cn/simple/llama-cpp-python/", timeout=20).read().decode()
m = re.findall(r'href="([^"]*llama_cpp_python-0\.3\.38\.tar\.gz[^"]*)"', html)
url = m[0]
if url.startswith("../"):
    url = "https://pypi.tuna.tsinghua.edu.cn/simple/llama-cpp-python/" + url
data = urllib.request.urlopen(url, timeout=180).read()
open("lcp.tar.gz", "wb").write(data)
with tarfile.open("lcp.tar.gz") as t:
    t.extractall(".")
print("source ok")
PYEOF
fi

echo "== 4/7 qwen4 分词器补丁 =="
# 基座与 AtomicChat 两个 GGUF 的 tokenizer.ggml.pre 都是 "qwen4"，
# 但 llama.cpp 的 pre-type 表里没有这个别名，会落到 DEFAULT 规则，
# 导致空格不清理、BPE merge 异常。映射到 QWEN35 规则并打开 ignore_merges。
python3 - <<'PYEOF'
p = "/workspace/src/llama_cpp_python-0.3.38/vendor/llama.cpp/src/llama-vocab.cpp"
s = open(p).read()
if 'tokenizer_pre == "qwen4"' in s:
    print("already patched")
else:
    old = """            } else if (
                    tokenizer_pre == "qwen35") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                clean_spaces = false;
"""
    new = old + """            } else if (
                    tokenizer_pre == "qwen4") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                ignore_merges = true;
                clean_spaces = false;
"""
    if s.count(old) != 1:
        raise SystemExit("patch anchor not found: llama-vocab.cpp 结构与预期不符，请检查源码版本")
    open(p, "w").write(s.replace(old, new))
    print("patched")
PYEOF

echo "== 5/7 编译 (HIP) =="
if [ ! -x "$V/build/bin/llama-server" ]; then
  cd "$V"
  export PATH=/opt/rocm/bin:$PATH
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
          -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build build --config Release -j "$(nproc)" --target llama-server
fi

echo "== 6/7 等待模型下载 =="
wait "$DL_PID" || true
STATE=$(cat "$WORK/models/.dl_state" 2>/dev/null || echo MISSING)
if [ "$STATE" != "MODEL_DONE" ]; then
  echo "模型下载未完整（state=$STATE），明细见 $LOG_DIR/dl.log" >&2
  exit 1
fi
du -sh "$MODEL_DIR"

echo "== 7/7 启动 =="
bash /workspace/start_llama.sh
sleep 3
curl -sf http://127.0.0.1:8080/health >/dev/null && echo "health ok" || echo "health 未就绪，查看 $LOG_DIR/server.log"
echo "done. 调用示例见 README"

# == 8/8 公网隧道（可选） ==
if [ -f /var/run/secrets/frp-self-service/install ]; then
  /var/run/secrets/frp-self-service/install >/dev/null 2>&1 || true
  "$HOME/.local/bin/rc-tunnel" expose --port 8080 2>&1 | tail -5 || true
fi
