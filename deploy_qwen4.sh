#!/bin/bash
# Qwen4-35B-A3B-abliterated 一键部署 (AMD Radeon Cloud / ROCm gfx1100)
# 冷启动约 25 分钟（模型下载与编译并行），幂等可重复执行
set -e
WORK=/workspace
MODEL_DIR=$WORK/models/unsloth-q4
LORA_DIR=$WORK/models/lora
SRC_DIR=$WORK/src
V=$SRC_DIR/llama_cpp_python-0.3.38/vendor/llama.cpp
M1=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
M2=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
S1=24719106144
S2=11520258240

echo "== 1/7 依赖 =="
if ! command -v cmake >/dev/null 2>&1; then
  sed -i "s|http://archive.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g" /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true
  apt-get update -qq && apt-get install -y -qq cmake
fi

echo "== 2/7 启动模型下载（后台） =="
mkdir -p $MODEL_DIR $LORA_DIR
download_model() {
  cd $MODEL_DIR
  [ -f $M1 ] && [ $(stat -c %s $M1) -eq $S1 ] || curl -sL -C - -o $M1 https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/UD-Q4_K_XL/$M1
  [ -f $M2 ] && [ $(stat -c %s $M2) -eq $S2 ] || curl -sL -C - -o $M2 https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/UD-Q4_K_XL/$M2
  if [ ! -s $LORA_DIR/abliterated-lora.gguf ]; then
    curl -sL -o $LORA_DIR/abliterated-lora.gguf https://hf-mirror.com/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf
  fi
  echo MODEL_DONE > $WORK/models/.dl_done
}
rm -f $WORK/models/.dl_done
download_model > $WORK/logs/dl.log 2>&1 &
DL_PID=$!

echo "== 3/7 源码 =="
if [ ! -f $V/CMakeLists.txt ]; then
  mkdir -p $SRC_DIR && cd $SRC_DIR
  python3 - <<PYEOF
import urllib.request, re, tarfile
html = urllib.request.urlopen("https://pypi.tuna.tsinghua.edu.cn/simple/llama-cpp-python/", timeout=20).read().decode()
m = re.findall(r'href="([^"]*llama_cpp_python-0\.3\.38\.tar\.gz[^"]*)"', html)
url = m[0]
if url.startswith("../"): url = "https://pypi.tuna.tsinghua.edu.cn/simple/llama-cpp-python/" + url
data = urllib.request.urlopen(url, timeout=180).read()
open("lcp.tar.gz","wb").write(data)
with tarfile.open("lcp.tar.gz") as t: t.extractall(".")
print("source ok")
PYEOF
fi

echo "== 4/7 qwen4 分词器补丁 =="
python3 - <<PYEOF
p="/workspace/src/llama_cpp_python-0.3.38/vendor/llama.cpp/src/llama-vocab.cpp"
s=open(p).read()
if 'tokenizer_pre == "qwen4"' not in s:
    old="""            } else if (
                    tokenizer_pre == "qwen35") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                clean_spaces = false;
"""
    new=old+"""            } else if (
                    tokenizer_pre == "qwen4") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                ignore_merges = true;
                clean_spaces = false;
"""
    assert s.count(old)==1, "patch anchor not found"
    open(p,"w").write(s.replace(old,new))
    print("patched")
else:
    print("already patched")
PYEOF

echo "== 5/7 编译 (HIP) =="
if [ ! -x $V/build/bin/llama-server ]; then
  cd $V
  export PATH=/opt/rocm/bin:$PATH
  HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
  cmake --build build --config Release -j $(nproc) --target llama-server
fi

echo "== 6/7 等待模型下载 =="
wait $DL_PID

echo "== 7/7 启动 =="
bash /workspace/start_llama.sh
echo "done. 健康检查: curl http://127.0.0.1:8080/health"

# == 8/8 公网隧道（可选） ==
if [ -f /var/run/secrets/frp-self-service/install ]; then
  /var/run/secrets/frp-self-service/install >/dev/null 2>&1 || true
  $HOME/.local/bin/rc-tunnel expose --port 8080 2>&1 | tail -5 || true
fi
