"""The parts of the installation that need Python: the detector's weights and this PC's own files.

Run by install.ps1. Files that already hold somebody's settings are left alone.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT = ROOT / "aoe2-agent"
CALL = ROOT / "general-call"
MODEL = AGENT / "packages/detection/src/inference/models/aoe2_yolo_v12_nms736.onnx"
MODEL_URL = "https://huggingface.co/martondobos/aoe2-entity-detector/resolve/v12/model.onnx"
MODEL_SHA256 = "838c1a10198f7629c761cda7bbb35ae4b61d60992c4d91899f4d025487d3a209"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_model() -> None:
    if MODEL.exists() and sha256(MODEL) == MODEL_SHA256:
        print("Already there.")
        return
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    part = MODEL.with_suffix(".part")
    with urllib.request.urlopen(MODEL_URL, timeout=60) as reply:
        part.write_bytes(reply.read())
    if (found := sha256(part)) != MODEL_SHA256:
        part.unlink()
        raise SystemExit(f"The recognition file arrived damaged ({found[:8]}). Run the installer again.")
    part.replace(MODEL)
    print("Downloaded and checked.")


def write_voice_call_config() -> None:
    """Claude starts the General's tools by full path, so this file differs on every PC."""
    server = {
        "command": str(AGENT / ".venv/Scripts/python.exe"),
        "args": [str(CALL / "army_tools.py")],
        "alwaysLoad": True,
    }
    (CALL / ".mcp.json").write_text(json.dumps({"mcpServers": {"army": server}}, indent=2), encoding="utf-8")


def write_settings() -> None:
    env = AGENT / ".env"
    if not env.exists():
        env.write_bytes((Path(__file__).parent / "default.env").read_bytes())


if __name__ == "__main__":
    get_model()
    write_voice_call_config()
    write_settings()
    sys.exit(0)
