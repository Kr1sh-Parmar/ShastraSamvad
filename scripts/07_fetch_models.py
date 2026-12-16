"""Download every model into models/ so the app runs with no network.

    python scripts/07_fetch_models.py

One-time, on a machine with internet. Copy models/ to the device afterwards
(or run this there before it goes offline). Once models/ exists, config.py
loads each model from it and desktop/main.js sets HF_HUB_OFFLINE, so nothing
reaches for the hub at runtime. Re-running skips whatever is already present.

Piper is separate (scripts/05_fetch_piper.py), and Silero VAD needs nothing:
the silero-vad pip package ships its own weights.

Everything downloads into models/.staging/ first and is renamed into place
only once complete: config._local() switches to a models/ dir the moment it
exists, so a half-written one would be loaded by any process importing config
mid-fetch. An interrupted run resumes from .staging/ next time.

Reads  nothing
Writes models/phi4-mini-q4.gguf, models/ggml-base.en.bin,
       models/bge-small-en-v1.5/, models/nli-deberta-v3-small/,
       models/faster-whisper-base/
"""
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend import config

# (repo id, file in that repo, where config expects it)
FILES = [
    # bartowski's Q4_K_M quant of microsoft/Phi-4-mini-instruct — the quant
    # config.py's embedded-deployment notes ask for.
    ("bartowski/microsoft_Phi-4-mini-instruct-GGUF",
     "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf", config.LLM_MODEL_PATH),
    ("ggerganov/whisper.cpp", "ggml-base.en.bin", config.WHISPER_CPP_MODEL_PATH),
]

# (repo id, local dir name) — dir names must match config._local() calls.
SNAPSHOTS = [
    ("BAAI/bge-small-en-v1.5", "bge-small-en-v1.5"),
    ("cross-encoder/nli-deberta-v3-small", "nli-deberta-v3-small"),
    # What faster-whisper resolves WHISPER_MODEL="base" to on the hub.
    ("Systran/faster-whisper-base", "faster-whisper-base"),
]
# PyTorch/safetensors weights only; the ONNX/OpenVINO/TF/Flax exports in these
# repos would multiply the download for formats nothing here loads.
# pytorch_model.bin duplicates model.safetensors in every repo that has it.
SKIP = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot",
        "pytorch_model.bin"]


def main() -> None:
    staging = config.MODELS / ".staging"
    staging.mkdir(parents=True, exist_ok=True)

    for repo, filename, out in FILES:
        if out.exists():
            print(f"{out.name} already present, skipping")
            continue
        print(f"{repo}/{filename} ...")
        got = hf_hub_download(repo, filename, local_dir=staging)
        os.replace(got, out)

    for repo, name in SNAPSHOTS:
        out = config.MODELS / name
        if out.is_dir():
            print(f"{name}/ already present, skipping")
            continue
        print(f"{repo} ...")
        tmp = staging / name
        snapshot_download(repo, local_dir=tmp, ignore_patterns=SKIP)
        shutil.rmtree(tmp / ".cache", ignore_errors=True)  # hub resume metadata
        os.replace(tmp, out)

    missing = [p.name for _, _, p in FILES if not p.exists()]
    missing += [n for _, n in SNAPSHOTS if not (config.MODELS / n).is_dir()]
    if not missing:
        shutil.rmtree(staging, ignore_errors=True)
    print(f"\n{'OK' if not missing else 'INCOMPLETE'} -> {config.MODELS}")
    if missing:
        raise SystemExit(f"missing: {', '.join(missing)} — see above.")


if __name__ == "__main__":
    main()
