# ACGTTS HTTP Server

`server.py` wraps the VITS engine in a small FastAPI service so it can be used
as a TTS backend by Shinsekai (or any HTTP client) without sharing process
state.

## Install

```bash
cd /home/ubuntu/ACGTTS
pip install -r requirements.txt            # torch / pykakasi / librosa / scipy ...
pip install -r requirements-server.txt     # fastapi / uvicorn / pydantic
```

Models are auto-downloaded from HuggingFace on first run into `./models/`.

## Start

```bash
cd /home/ubuntu/ACGTTS
python server.py --host 127.0.0.1 --port 9885
```

Useful flags:
* `--model models/jp_1196000.pth` – explicit JP checkpoint (otherwise auto-download).
* `--zh-model models/zh_323000.pth` – explicit ZH checkpoint (otherwise auto-download on first `lang=zh` request).
* `--preload-zh` – load the ZH model at startup instead of lazily.
* `--device cuda` – force CUDA; default is `auto` (CUDA if available, else CPU).

## API

### `POST /tts`
Synthesize a single utterance. Returns `audio/wav` (22050 Hz, mono int16).

```json
{
  "text": "こんにちは",
  "character_name": "绫地宁宁",
  "lang": "ja",
  "length_scale": 1.0,
  "noise_scale": 0.667,
  "noise_scale_w": 0.8
}
```

* `lang` accepts `ja` (default) or `zh`. ZH uses the two-stage (ZH acoustic → JP voice-conversion) chain.
* `length_scale`: `None` = language default (`1.0` for ja, `1.5` for zh). Larger = slower.
* `character_name` is resolved via `character_map.json`. You can also pass the literal `"sid:3"`.

### `POST /switch_character`
Pin the default character for future `/tts` calls (also re-resolves `default_sid`).

```json
{ "character_name": "绫地宁宁" }
```

### `GET /characters`
Returns the contents of `character_map.json` (default sid, fallback flag, and the
full name→sid map).

### `GET /health`
Readiness probe. Returns `jp_loaded`, `zh_loaded`, `device`, `sample_rate`.

## curl quick check

```bash
# Health
curl http://127.0.0.1:9885/health

# List characters
curl http://127.0.0.1:9885/characters

# JP synthesis
curl -X POST http://127.0.0.1:9885/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"こんにちは","character_name":"绫地宁宁","lang":"ja"}' \
  --output /tmp/test_ja.wav

# ZH synthesis (first call lazy-loads the ZH model)
curl -X POST http://127.0.0.1:9885/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好世界","character_name":"绫地宁宁","lang":"zh"}' \
  --output /tmp/test_zh.wav

ffprobe /tmp/test_ja.wav   # expect: 22050 Hz, 1 channel, s16le
```

## Character map (`character_map.json`)

The file lives next to `server.py` and is **hot-reloaded** (keyed on file mtime),
so you can append Shinsekai-specific character names without restarting:

```json
{
  "default_sid": 0,
  "fallback_to_first_match": true,
  "characters": {
    "绫地宁宁": 0,
    "秦彻": 1
  }
}
```

Resolution order for a request's `character_name`:
1. Empty → `default_sid`.
2. Literal `sid:<N>` → that integer.
3. Exact key match in `characters`.
4. If `fallback_to_first_match` is `true`, case-insensitive substring match against any key.
5. Otherwise → `default_sid`.

## Wiring it up in Shinsekai

In `data/config/api.yaml`:

```yaml
gpt_sovits_url: http://127.0.0.1:9885/
tts_provider: acg-tts
tts_extra_configs:
  acg-tts:
    default_length_scale: 1.0
```

Then start Shinsekai normally; the `ACGTTSAdapter` will POST to the URL above.
