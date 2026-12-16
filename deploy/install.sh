#!/usr/bin/env bash
# Shastra Samvad: one-time install on a Jetson Orin Nano (JetPack 6, Ubuntu 22.04, aarch64).
#
#   cd /path/to/shastra-samvad && bash deploy/install.sh
#
# Run as the normal desktop user (not root); it calls sudo where needed.
# Safe to re-run: every step skips work that is already done. Needs internet
# once; after this the app runs offline. See deploy/README.md.
set -euo pipefail

if [ "$(id -u)" -eq 0 ]; then
  echo "Run this as your normal user, not with sudo." >&2
  exit 1
fi
if [ ! -f backend/main.py ] || [ ! -f desktop/package.json ]; then
  echo "Run this from the repo root (the folder with backend/ and desktop/)." >&2
  exit 1
fi
APP_DIR="$(pwd)"

# JetPack installs CUDA here but does not put nvcc on PATH.
export PATH="/usr/local/cuda/bin:$PATH"
export CUDACXX=/usr/local/cuda/bin/nvcc
# Orin is compute capability 8.7. CMake reads CUDAARCHS, so both the llama.cpp
# and whisper.cpp builds compile for this GPU only (much faster build).
export CUDAARCHS=87

echo "== 1/9 apt packages"
sudo apt-get update
sudo apt-get install -y \
  python3-venv python3-dev python3-pip build-essential cmake git curl ca-certificates pkg-config \
  libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 libgtk-3-0 libgbm1 \
  libasound2 libxss1 libxtst6 libxshmfence1 libnotify4 alsa-utils

echo "== 2/9 Node.js"
# Ubuntu 22.04's own nodejs is v12, too old for current npm lockfiles, so use
# NodeSource's LTS line. Only Electron's npm install needs it; Electron bundles
# its own Node at runtime.
if ! command -v node >/dev/null || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 18 ]; then
  curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
  sudo apt-get install -y nodejs
fi
node --version

echo "== 3/9 Python venv"
[ -x venv/bin/python ] || python3 -m venv venv
# A venv copied over from the Windows laptop has venv/Scripts, not venv/bin, so
# the check above still creates a fresh one.
PY="$APP_DIR/venv/bin/python"
"$PY" -m pip install --upgrade pip wheel setuptools

echo "== 4/9 torch + torchaudio (NVIDIA Jetson wheels)"
# Not PyPI: PyPI's aarch64 torch has no Jetson (Tegra) CUDA support.
# The index has moved host before; see requirements-jetson.txt if this 404s.
TORCH_INDEX="${TORCH_INDEX:-https://pypi.jetson-ai-lab.io/jp6/cu126}"
if ! "$PY" -c "import torch, torchaudio" 2>/dev/null; then
  "$PY" -m pip install --index-url "$TORCH_INDEX" torch torchaudio
fi
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"

echo "== 5/9 llama-cpp-python (CUDA build, ~20-40 min the first time)"
# To force a rebuild: venv/bin/pip uninstall -y llama-cpp-python, then re-run.
if ! "$PY" -c "import llama_cpp" 2>/dev/null; then
  CMAKE_ARGS="-DGGML_CUDA=on" "$PY" -m pip install --no-cache-dir llama-cpp-python
fi

echo "== 6/9 pywhispercpp (whisper.cpp)"
# GGML_CUDA=1 builds whisper.cpp against CUDA, per pywhispercpp's README. If that
# build fails, fall back to the CPU build: base.en is small enough that the
# Orin's CPU still transcribes a short question in about a second or two.
if ! "$PY" -c "import pywhispercpp" 2>/dev/null; then
  GGML_CUDA=1 "$PY" -m pip install --no-cache-dir git+https://github.com/absadiki/pywhispercpp \
    || { echo "!! CUDA build of pywhispercpp failed, installing the CPU build"; \
         "$PY" -m pip install --no-cache-dir pywhispercpp; }
fi

echo "== 7/9 remaining Python deps"
"$PY" -m pip install -r requirements-jetson.txt

echo "== 8/9 Piper TTS (linux aarch64)"
# Same release as scripts/05_fetch_piper.py, aarch64 build. The tarball's top
# level is piper/, so extracting at the repo root fills piper/ and leaves the
# voice files you copied there alone.
PIPER_RELEASE=2023.11.14-2
if [ ! -x piper/piper ]; then
  curl -fL "https://github.com/rhasspy/piper/releases/download/${PIPER_RELEASE}/piper_linux_aarch64.tar.gz" \
    | tar -xz -C "$APP_DIR"
fi
echo "hello" | piper/piper --model piper/en_US-lessac-medium.onnx --output_file /tmp/shastra-piper-test.wav \
  && echo "piper OK" || echo "!! piper did not run (is the voice in piper/? see below)"

echo "== 9/9 Electron"
(cd desktop && npm ci)
# Electron's setuid sandbox helper must be root-owned with mode 4755.
SANDBOX="desktop/node_modules/electron/dist/chrome-sandbox"
if sudo chown root:root "$SANDBOX" && sudo chmod 4755 "$SANDBOX"; then
  echo "chrome-sandbox OK"
else
  echo "!! Could not fix $SANDBOX. Fallback: run with --no-sandbox, i.e. change"
  echo "   the kiosk script in desktop/package.json to: electron . --kiosk --no-sandbox"
fi

# Autostart at login. sed uses | as the delimiter, so the path must not contain |.
mkdir -p ~/.config/autostart
sed "s|@APP_DIR@|$APP_DIR|g" deploy/shastra.desktop > ~/.config/autostart/shastra.desktop
echo "autostart -> ~/.config/autostart/shastra.desktop"

echo "== Checking models and data (copied from the laptop, not downloaded here)"
missing=0
for f in models/phi4-mini-q4.gguf models/ggml-base.en.bin models/bge-small-en-v1.5 \
         models/nli-deberta-v3-small data/index data/chunks data/crossref \
         piper/en_US-lessac-medium.onnx piper/en_US-lessac-medium.onnx.json; do
  if [ ! -e "$f" ]; then
    echo "  MISSING: $f"
    missing=1
  fi
done
if [ "$missing" -eq 1 ]; then
  echo "!! Copy the missing files from the laptop (scripts/07_fetch_models.py fills models/;"
  echo "   scripts 00-04 build data/). The app will not start its pipeline without them."
else
  echo "  all present"
fi

cat <<'EOF'

Done. Reboot (or log out and in) and the app starts full-screen.
Test it now without rebooting:  cd desktop && npm run kiosk

For best performance (not run automatically):
  sudo nvpmodel -m 0 && sudo jetson_clocks
(List the power modes with: sudo nvpmodel -q --verbose. On JetPack 6.2 the
 faster "MAXN SUPER" mode has a different number than 0.)
EOF
