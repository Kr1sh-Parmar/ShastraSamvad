# Bringing up a fresh Jetson Orin Nano

Target: Jetson Orin Nano 8GB Developer Kit, JetPack 6 (Ubuntu 22.04, aarch64, CUDA 12).
The install needs internet once. After that the app runs offline.

## 1. Flash JetPack 6
Use NVIDIA SDK Manager, or the SD-card image for the Orin Nano dev kit. Finish the
Ubuntu first-boot setup and create the desktop user that will run the kiosk. Turn
on **automatic login** for that user (Settings → Users), so the app starts with no
keyboard attached.

## 2. Copy the app over
On the laptop, `scripts/07_fetch_models.py` fills `models/` and scripts 00–04 build `data/`.
Copy these to the Jetson (USB stick or `scp -r`) so they end up in one folder:

```
shastra-samvad/            the repo (git clone, or a copy WITHOUT venv/ and desktop/node_modules/)
  models/phi4-mini-q4.gguf
  models/ggml-base.en.bin
  models/bge-small-en-v1.5/
  models/nli-deberta-v3-small/
  data/index/  data/chunks/  data/crossref/
  piper/en_US-lessac-medium.onnx
  piper/en_US-lessac-medium.onnx.json
```

Don't copy the laptop's `venv/`, `desktop/node_modules/` or `piper/*.exe`/`*.dll`.
They are Windows x86 builds and won't run on the Jetson. Put the folder somewhere
without spaces or `|` in its path, for example `~/shastra-samvad`.

## 3. Run the installer
```
cd ~/shastra-samvad
bash deploy/install.sh
```
The first run takes about 30–60 min, mostly the CUDA build of llama.cpp. It installs
apt packages, Node 22, the venv, Jetson torch, llama-cpp-python and pywhispercpp
(both built for CUDA), the rest of the Python deps, Piper for aarch64 and Electron.
It then adds the autostart entry and lists any missing model or data files. Re-running
the script is safe.

For full speed (the script only prints this):
```
sudo nvpmodel -m 0 && sudo jetson_clocks
```
`sudo nvpmodel -q --verbose` lists the modes. On JetPack 6.2 the "MAXN SUPER" mode
has its own number.

## 4. Reboot
```
sudo reboot
```
The app starts full-screen at login. Its output goes to `shastra.log` in the repo
folder. To test without a reboot, run `cd desktop && npm run kiosk`. To leave
kiosk mode, press Alt+F4 or switch to a terminal with Ctrl+Alt+F3.

## Troubleshooting

**Blank or white window / the sandbox error `chrome-sandbox ... mode 4755`.**
Re-run `install.sh`, which fixes the setuid helper. If that still fails, change the
`kiosk` script in `desktop/package.json` to `electron . --kiosk --no-sandbox`.

**Slow UI or GPU problems.** Print the same feature table that `chrome://gpu` shows:
```
cd desktop
echo 'require("electron").app.whenReady().then(()=>{console.log(require("electron").app.getGPUFeatureStatus());process.exit(0)})' > /tmp/gpu.js
npx electron /tmp/gpu.js
```
Check that `webgl` and `gpu_compositing` say `enabled`. If they don't, try adding
`--ignore-gpu-blocklist` or `--use-gl=egl` after `--kiosk`. This only matters for an
avatar. The plain UI is fine in software.

**The mic hears nothing.** List the capture devices with `arecord -l`, then pick
the USB mic in Settings → Sound → Input (or `pavucontrol`). Chromium uses the
system default input. Test it with `arecord -d 3 -f cd /tmp/t.wav && aplay /tmp/t.wav`.
Then tune the mic gain and VAD threshold in the app's settings.

**Out of memory / crashes during an answer.** Run `tegrastats` in a terminal
while you ask a question. RAM should stay below about 7 GB of the 8 GB. The models
take about 2.8 GB and Electron about 300 MB. If RAM runs out, lower
`LLM_GPU_LAYERS` or set `NLI_MODEL_LAZY = True` in `backend/config.py`.

**Backend never gets past the splash.** Check `shastra.log`. Usually a file
listed as `MISSING` at the end of `install.sh` is the cause. Run the backend by hand
to see the error: `SHASTRA_EMBEDDED=1 venv/bin/python -m uvicorn backend.main:app`.

**torch says `cuda: False`.** You got a non-Jetson wheel. Run
`venv/bin/pip uninstall -y torch torchaudio` and re-run `install.sh`. If the index
moved, use `TORCH_INDEX=<new url> bash deploy/install.sh`.
