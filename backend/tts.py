"""Speech out. Piper when it's installed, browser speechSynthesis until then.

Same endpoint either way, so dropping Piper in later changes nothing upstream.
"""
import subprocess
import tempfile
from pathlib import Path

from . import config


def available() -> bool:
    return (not config.USE_BROWSER_TTS
            and config.PIPER_BIN.exists() and config.PIPER_VOICE.exists())


def synth(text: str) -> bytes | None:
    """-> WAV bytes, or None meaning 'client, speak this yourself'."""
    if not available():
        return None
    # To a file, not `--output_file -`: Windows piper.exe writes stdout in text
    # mode, so every 0x0A byte in the WAV gains a 0x0D and the audio is garbled.
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "out.wav"
        subprocess.run(
            [str(config.PIPER_BIN), "--model", str(config.PIPER_VOICE),
             "--output_file", str(out)],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return out.read_bytes() if out.exists() and out.stat().st_size else None
