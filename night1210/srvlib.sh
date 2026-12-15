#!/bin/bash
# Shared server lifecycle for the night-1210 eval stages.
# WINPID protocol: never taskkill by image name (that killed sibling runs on 11/22).
PORT=${PORT:-18099}
SRV_BIN=/c/MyData/Development/QoderTest/lsa_stage2_gpu/llama.cpp/build-vk/bin/llama-server.exe

srv_kill() {
  local w
  w=$(ps -W 2>/dev/null | awk 'tolower($0) ~ /llama-server/ {print $4}' | head -1)
  if [ -n "$w" ]; then taskkill //F //PID "$w" >/dev/null 2>&1; fi
  for _ in $(seq 1 40); do
    curl -s -m 1 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || return 0
    sleep 1
  done
  return 1
}

srv_start() { # adapter_or_empty logfile
  local ad=$1 log=$2
  local args=()
  [ -n "$ad" ] && args+=(--lora "$ad")
  # a missing adapter file must fail here: llama-server keeps running without it and every
  # number measured on that server would silently be the base model's
  if [ -n "$ad" ] && [ ! -f "$ad" ]; then
    echo "srv_start: adapter '$ad' does not exist" >&2
    return 1
  fi
  GGML_VK_OUT_PROD_F16=0 GGML_VK_FORCE_F32_ACC=1 \
    "$SRV_BIN" -m qwen35-08b-f16.gguf -c 1024 -ngl 99 -t 8 --port "$PORT" \
      --host 127.0.0.1 --no-warmup -np "${SRV_NP:-1}" "${args[@]}" > "$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 90); do
    if curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -qa '"ok"'; then
      sleep 1
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "srv_start: server exited early:" >&2
      tail -n 5 "$log" >&2
      return 1
    fi
    sleep 2
  done
  return 1
}
