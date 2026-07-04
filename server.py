"""ACGTTS FastAPI HTTP service.

Loads the VITS models once at startup and exposes a small HTTP API that the
Shinsekai ``ACGTTSAdapter`` (or any other client) can call:

* ``POST /tts``               – synthesize a single utterance
* ``POST /switch_character``  – switch the in-memory default character
* ``GET  /characters``        – list known character names + sids
* ``GET  /health``            – readiness probe

Models:
* JP model is loaded eagerly on startup.
* ZH model is loaded lazily on the first ``lang='zh'`` request.

Character→sid resolution reads ``character_map.json`` next to this file. The
file is reloaded when its mtime changes, so you can append new mappings (e.g.
your Shinsekai character names) without restarting the server.

Run:
    cd /home/ubuntu/ACGTTS
    python server.py --host 127.0.0.1 --port 9885
"""

from __future__ import annotations

import argparse
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io.wavfile import write as wav_write

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, JSONResponse
from pydantic import BaseModel, Field

from acg_engine import ACGEngine


_HERE = Path(__file__).resolve().parent
_DEFAULT_CONFIG = _HERE / "configs" / "acg_base.json"
_DEFAULT_CHAR_MAP = _HERE / "character_map.json"


# ---------------------------------------------------------------- models

class TTSRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize.")
    character_name: str = Field("", description="Character name; resolved via character_map.json.")
    lang: str = Field("ja", description="'ja' or 'zh'. Defaults to ja.")
    length_scale: float | None = Field(None, description="Speech-rate scale. None = language default (1.0 ja / 1.5 zh).")
    noise_scale: float = Field(0.667, description="VITS noise scale σ.")
    noise_scale_w: float = Field(0.8, description="VITS noise scale for duration predictor.")


class SwitchCharacterRequest(BaseModel):
    character_name: str = Field(..., description="Character name to pin as default for future /tts calls.")


# ---------------------------------------------------------------- state

class _ServerState:
    """Holds engine + character-map (re)loaded state with thread safety."""

    def __init__(self, engine: ACGEngine, char_map_path: Path):
        self.engine = engine
        self.char_map_path = char_map_path
        self._lock = threading.Lock()
        self._char_map: dict[str, Any] = {}
        self._char_map_mtime: float = -1.0
        self.default_sid: int = 0
        self.default_character_name: str = ""
        self._reload_char_map_locked()

    # ----- char map (mtime-cached, hot-reloadable) -----

    def _reload_char_map_locked(self) -> None:
        if not self.char_map_path.exists():
            print(f"[server] character map not found at {self.char_map_path}, using empty map.")
            self._char_map = {"default_sid": 0, "fallback_to_first_match": True, "characters": {}}
            self.default_sid = 0
            return
        mtime = self.char_map_path.stat().st_mtime
        if mtime == self._char_map_mtime:
            return
        try:
            with self.char_map_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[server] failed to parse {self.char_map_path}: {e}; keeping previous map.")
            return
        self._char_map = data
        self._char_map_mtime = mtime
        self.default_sid = int(data.get("default_sid", 0))
        print(f"[server] character map reloaded ({len(data.get('characters', {}))} entries).")

    def refresh_char_map(self) -> None:
        with self._lock:
            self._reload_char_map_locked()

    def resolve_sid(self, character_name: str) -> int:
        """Resolves a character name to a speaker ID.

        Supports the literal form ``sid:<N>``; otherwise consults
        ``character_map.json``. Falls back to ``default_sid`` when missing.
        """
        with self._lock:
            self._reload_char_map_locked()
            chars = self._char_map.get("characters", {})
            fallback = bool(self._char_map.get("fallback_to_first_match", True))

        name = (character_name or "").strip()
        if not name:
            return self.default_sid

        if name.lower().startswith("sid:") or name.lower().startswith("sid："):
            try:
                return int(name.split(":", 1)[-1].strip())
            except ValueError:
                pass  # fall through to map lookup / default

        if name in chars:
            return int(chars[name])

        if fallback:
            # Case-insensitive substring match against known keys.
            lower = name.lower()
            for k, v in chars.items():
                if lower == k.lower() or lower in k.lower() or k.lower() in lower:
                    return int(v)
        return self.default_sid

    def list_characters(self) -> dict[str, Any]:
        with self._lock:
            self._reload_char_map_locked()
            # Return a defensive copy.
            return {
                "default_sid": self.default_sid,
                "fallback_to_first_match": self._char_map.get("fallback_to_first_match", True),
                "characters": dict(self._char_map.get("characters", {})),
            }


_STATE: _ServerState | None = None


def get_state() -> _ServerState:
    global _STATE
    if _STATE is None:
        raise RuntimeError("Server state not initialized.")
    return _STATE


# ---------------------------------------------------------------- app

app = FastAPI(title="ACGTTS", version="1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    state = get_state()
    return {
        "status": "ok",
        "jp_loaded": state.engine.net_g is not None,
        "zh_loaded": state.engine.zh_netg is not None,
        "device": state.engine.device,
        "sample_rate": 22050,
        "default_sid": state.default_sid,
    }


@app.get("/characters")
def characters() -> dict[str, Any]:
    return get_state().list_characters()


@app.post("/switch_character")
def switch_character(req: SwitchCharacterRequest) -> dict[str, Any]:
    state = get_state()
    name = (req.character_name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="character_name is empty")
    state.default_character_name = name
    state.default_sid = state.resolve_sid(name)
    return {"character_name": name, "sid": state.default_sid}


@app.post("/tts")
def tts(req: TTSRequest) -> Response:
    state = get_state()
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is empty")

    sid = state.resolve_sid(req.character_name)
    lang = (req.lang or "ja").lower()
    if lang not in ("ja", "zh"):
        lang = "ja"

    try:
        audio, sr = state.engine.synthesize(
            text=text,
            sid=sid,
            lang=lang,
            length_scale=req.length_scale,
            noise_scale=req.noise_scale,
            noise_scale_w=req.noise_scale_w,
        )
    except Exception as e:
        import traceback
        print(f"[server] synthesis failed: {type(e).__name__}: {e!r}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"synthesis failed: {type(e).__name__}: {e}",
        ) from e

    # Convert float32 [-1,1] → int16 PCM WAV in-memory.
    audio_i16 = np.clip(audio, -1.0, 1.0)
    audio_i16 = (audio_i16 * 32767).astype(np.int16)
    buf = io.BytesIO()
    wav_write(buf, sr, audio_i16)
    wav_bytes = buf.getvalue()

    return Response(content=wav_bytes, media_type="audio/wav")


# ---------------------------------------------------------------- entry

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9885)
    p.add_argument("--config", default=str(_DEFAULT_CONFIG))
    p.add_argument("--model", default=None, help="JP model path. Auto-downloads if omitted.")
    p.add_argument("--zh-model", default=None, help="ZH model path. Loaded lazily if omitted.")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--character-map", default=str(_DEFAULT_CHAR_MAP))
    p.add_argument("--preload-zh", action="store_true", help="Load ZH model at startup instead of lazily.")
    return p.parse_args()


def main() -> None:
    global _STATE
    args = _parse_args()

    print(f"[server] loading engine: config={args.config}, model={args.model}, device={args.device}")
    engine = ACGEngine(
        config_path=args.config,
        jp_model_path=args.model,
        device=args.device,
    )
    if args.preload_zh:
        engine.ensure_zh_loaded(args.zh_model)

    _STATE = _ServerState(engine=engine, char_map_path=Path(args.character_map))

    # Imported lazily so the engine can fail-fast before uvicorn grabs the port.
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
