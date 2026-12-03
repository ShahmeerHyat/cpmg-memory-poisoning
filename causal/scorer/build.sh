#!/usr/bin/env bash
# Builds lpscore against a local llama.cpp checkout (default ~/llama.cpp, CUDA build in build/).
set -euo pipefail
LLAMA=${LLAMA_CPP:-$HOME/llama.cpp}
cd "$(dirname "$0")"
g++ -O2 -std=c++17 lpscore.cpp -o lpscore \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" -I"$LLAMA/vendor" \
  -L"$LLAMA/build/bin" -lllama -lggml -lggml-base \
  -Wl,-rpath,"$LLAMA/build/bin"
echo built "$(pwd)/lpscore"
