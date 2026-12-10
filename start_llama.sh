#!/bin/bash
# 启动 Qwen4-35B-A3B-abliterated (GGUF Q4_K_XL + LoRA)
cd /workspace/src/llama_cpp_python-0.3.38/vendor/llama.cpp
pkill -f llama-server 2>/dev/null
sleep 1
nohup ./build/bin/llama-server \
  -m /workspace/models/unsloth-q4/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --lora /workspace/models/lora/abliterated-lora.gguf \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 -c 32768 --jinja \
  --alias qwen4-35b-abliterated \
  --api-key sk-qwen4-rc-9f3a7c2e5b1d4a68 \
  > /workspace/logs/server.log 2>&1 &
echo $! > /workspace/server.pid
echo started pid=$(cat /workspace/server.pid)
