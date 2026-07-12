#!/usr/bin/env bash
# Build FAISS with the Apple Metal GPU backend and install its Python bindings
# into the current environment. Run this AFTER activating your venv.
#
# Metal FAISS is not published as a wheel, so it must be built from source. The
# backend auto-enables on Apple Silicon (Darwin arm64); this script sets the flag
# explicitly and disables the CUDA backend.
#
# Prerequisites (macOS):
#   xcode-select --install
#   brew install cmake swig libomp
#
# Point FAISS_SRC at your FAISS checkout (defaults to a sibling ../faiss clone).
set -euo pipefail

FAISS_SRC="${FAISS_SRC:-$(cd "$(dirname "$0")/../.." && pwd)/faiss}"

if [[ ! -d "$FAISS_SRC" ]]; then
  echo "FAISS source not found at: $FAISS_SRC" >&2
  echo "Clone it (git clone https://github.com/facebookresearch/faiss) or set FAISS_SRC." >&2
  exit 1
fi

echo "Building FAISS (Metal) from: $FAISS_SRC"
cd "$FAISS_SRC"

cmake -B build . \
  -DFAISS_ENABLE_GPU=OFF \
  -DFAISS_ENABLE_METAL=ON \
  -DFAISS_ENABLE_PYTHON=ON \
  -DBUILD_TESTING=OFF \
  -DFAISS_OPT_LEVEL=generic \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)"

make -C build -j"$(sysctl -n hw.ncpu)" faiss
make -C build -j"$(sysctl -n hw.ncpu)" swigfaiss

pip install "build/faiss/python"

echo "Verifying Metal device visibility..."
python - <<'PY'
import faiss
n = faiss.get_num_gpus()
print(f"faiss.get_num_gpus() = {n}")
print("Metal GPU is available." if n > 0 else "No Metal GPU detected (search will use CPU).")
PY

echo "Done. The service will offload the FAISS index to Metal automatically"
echo "(disable with FAISS_USE_GPU=0)."
