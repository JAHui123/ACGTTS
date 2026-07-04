"""ACGTTS command-line synthesis entry point.

The model-loading and inference logic now lives in :mod:`acg_engine`; this
module preserves the original ``python gen_audio.py ...`` CLI for backwards
compatibility.
"""

import argparse

from scipy.io.wavfile import write

from acg_engine import ACGEngine, _download_model, _JP_URL, _ZH_URL
import vits.text as text


def _build_parser() -> argparse.ArgumentParser:
    parse = argparse.ArgumentParser()
    parse.add_argument("-c", "--config", default="./configs/acg_base.json", type=str, help="Config file")
    parse.add_argument("-t", "--text", type=str, required=True, help="Text")
    parse.add_argument("-m", "--model", default=None, type=str, help="model path")
    parse.add_argument("-o", "--output", default="test.wav", type=str, help="output wav file path")
    parse.add_argument("--sid", default=0, type=int, help="SID of the character")
    parse.add_argument("--cuda", default=False, action="store_true", help="use cuda")
    parse.add_argument("--zh", default=False, action="store_true", help="use chinese language")
    parse.add_argument("--old", default=False, action="store_true", help="use old model")
    return parse


def main() -> None:
    args = _build_parser().parse_args()

    device = 'cuda' if args.cuda else 'cpu'

    # Resolve JP / ZH checkpoint paths (download on demand, same as the original).
    if args.model is None:
        jp_model_path = _download_model(_JP_URL, _JP_URL.split('/')[-1])
        zh_model_path = _download_model(_ZH_URL, _ZH_URL.split('/')[-1]) if args.zh else None
    else:
        jp_model_path = args.model
        zh_model_path = 'zh_323000.pth' if args.zh else None

    engine = ACGEngine(config_path=args.config, jp_model_path=jp_model_path, device=device)

    # ``--old`` falls back to the legacy single-pass transliteration path that
    # did not run pykakasi; the engine only exposes the modern path, so emulate
    # the old behaviour by pre-cleaning the text before handing it to the JP
    # synthesizer.
    if args.old:
        cleaned = text._clean_text(
            ' '.join([i for i in list(args.text) if i != ' ']),
            ['transliteration_cleaners'],
        )
        audio, sr = engine._synthesize_jp(cleaned, args.sid, 1.0, 0.667, 0.8)
    else:
        audio, sr = engine.synthesize(
            args.text, sid=args.sid,
            lang='zh' if args.zh else 'ja',
        )
        _ = zh_model_path  # zh_model_path only used for download trigger above

    write(args.output, sr, audio)
    print(f"[gen_audio] wrote {args.output} ({sr} Hz)")


if __name__ == "__main__":
    main()
