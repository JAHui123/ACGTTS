"""ACGTTS inference engine.

Extracts the model-loading and synthesis logic from ``gen_audio.py`` so the same
code path can be shared by the original CLI (``gen_audio.py``) and the new
FastAPI server (``server.py``).

The engine always keeps the JP model resident; the ZH model is loaded lazily on
the first ``synthesize(..., lang='zh')`` call.
"""

from __future__ import annotations

import os
import math
import requests
import tqdm
import numpy as np
import torch

import vits.commons as commons
import vits.utils as utils
from vits.models import SynthesizerTrn
from vits.text import _clean_text, _symbol_to_id
from vits.text.symbols import symbols
from vits.mel_processing import spectrogram_torch

from pykakasi import kakasi


# HuggingFace model URLs (mirrored from gen_audio.py).
_JP_URL = 'https://huggingface.co/chinoll/ACGTTS/resolve/main/new/acg_base/jp_1196000.pth'
_ZH_URL = 'https://huggingface.co/chinoll/ACGTTS/resolve/main/new/acg_base/zh_323000.pth'

# Fixed constants reproduced from gen_audio.py for the ZH double-model chain.
_ZH_CLONE_SID = 5     # csid passed to zh_netg.infer
_ZH_SRC_SID = 8       # sid_src for voice_conversion
_SAMPLE_RATE = 22050  # both JP and ZH outputs share this rate


def _download_model(model_url: str, model_name: str) -> str:
    """Downloads a model from ``model_url`` into ``models/{model_name}`` (cwd-relative)."""
    if not os.path.exists('models'):
        os.makedirs('models')
    if os.path.exists(f'models/{model_name}'):
        return f'models/{model_name}'

    response = requests.get(model_url, stream=True)
    data_size = math.ceil(int(response.headers['Content-Length']) / 1024)
    with open(f'models/{model_name}', 'wb') as f:
        for data in tqdm.tqdm(
            iterable=response.iter_content(1024),
            total=data_size,
            desc=f'正在下载{model_name}',
            unit='KB',
        ):
            f.write(data)
    return f'models/{model_name}'


def _get_text(text: str, hps) -> torch.LongTensor:
    """Tokenizes ``text`` after running the configured cleaners.

    Unlike ``vits.text.text_to_sequence``, symbols that aren't in the model's
    symbol table (e.g. ``-``, ``~``, digits, emoji, unhandled punctuation that
    survives ``unidecode``) are **dropped** instead of raising ``KeyError``.
    This matches the practical behaviour of most VITS inference forks and lets
    real-world chat text (which routinely contains hyphens, tildes, brackets)
    flow through without 500-ing the request.
    """
    cleaned = _clean_text(text, hps.data.text_cleaners)
    sequence: list[int] = []
    skipped: set[str] = set()
    for ch in cleaned:
        sid = _symbol_to_id.get(ch)
        if sid is None:
            skipped.add(ch)
            continue
        sequence.append(sid)
    if skipped:
        print(f"[ACGEngine] dropped {len(skipped)} unsupported symbol(s): "
              f"{sorted(skipped)!r}")
    if not sequence:
        # Avoid a degenerate empty tensor that would crash VITS downstream;
        # emit a single pad token so the model still returns ~silence.
        sequence = [0]
    if hps.data.add_blank:
        sequence = commons.intersperse(sequence, 0)
    return torch.LongTensor(sequence)


class ACGEngine:
    """Loads VITS models and runs Japanese / Chinese synthesis.

    Args:
        config_path: Path to ``acg_base.json``.
        jp_model_path: Path to the JP checkpoint (``jp_1196000.pth``). If ``None``,
            the engine downloads it from HuggingFace on first use.
        device: ``'auto'``, ``'cuda'``, or ``'cpu'``. ``'auto'`` picks CUDA when
            available.
    """

    def __init__(self, config_path: str, jp_model_path: str | None = None, device: str = 'auto'):
        self.hps = utils.get_hparams_from_file(config_path)

        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device

        # JP model is mandatory and loaded eagerly.
        if jp_model_path is None:
            jp_model_path = _download_model(_JP_URL, _JP_URL.split('/')[-1])

        self.jp_model_path = jp_model_path
        self.net_g = self._build_model()
        self.net_g.load_state_dict(torch.load(jp_model_path, map_location='cpu'))
        self.net_g = self.net_g.to(self.device)
        _ = self.net_g.eval()
        print(f"[ACGEngine] JP model loaded from {jp_model_path} on {self.device}")

        # ZH model is optional / lazy.
        self.zh_netg: SynthesizerTrn | None = None
        self.zh_model_path: str | None = None

        # Cache a single pykakasi instance for JP romanization.
        self._kakasi = kakasi()

    # ------------------------------------------------------------------ model

    def _build_model(self) -> SynthesizerTrn:
        return SynthesizerTrn(
            len(symbols),
            self.hps.data.filter_length // 2 + 1,
            self.hps.train.segment_size // self.hps.data.hop_length,
            n_speakers=self.hps.data.n_speakers,
            **self.hps.model,
        )

    def ensure_zh_loaded(self, zh_model_path: str | None = None) -> None:
        """Lazily loads the ZH checkpoint on first use.

        Idempotent: subsequent calls are no-ops once the ZH model is loaded.
        """
        if self.zh_netg is not None:
            return
        if zh_model_path is None:
            zh_model_path = _download_model(_ZH_URL, _ZH_URL.split('/')[-1])
        self.zh_model_path = zh_model_path
        zh_netg = self._build_model()
        zh_netg.load_state_dict(torch.load(zh_model_path, map_location='cpu'))
        self.zh_netg = zh_netg.to(self.device)
        _ = self.zh_netg.eval()
        print(f"[ACGEngine] ZH model loaded from {zh_model_path} on {self.device}")

    # ---------------------------------------------------------------- synth

    def synthesize(
        self,
        text: str,
        sid: int,
        lang: str = 'ja',
        length_scale: float | None = None,
        noise_scale: float = 0.667,
        noise_scale_w: float = 0.8,
    ) -> tuple[np.ndarray, int]:
        """Synthesizes speech.

        Args:
            text: Input text. For ``lang='ja'`` any mix of kanji/kana is accepted;
                pykakasi converts it to kana first. For ``lang='zh'`` the text is
                passed through verbatim (the ZH model handles Chinese characters
                directly).
            sid: Speaker ID (0..108).
            lang: ``'ja'`` or ``'zh'``.
            length_scale: Controls speech rate. ``None`` falls back to the
                language default (1.0 for JP, 1.5 for ZH).
            noise_scale / noise_scale_w: VITS sampling noise params.

        Returns:
            ``(audio_float32, sample_rate)`` tuple.
        """
        lang = (lang or 'ja').lower()
        if lang not in ('ja', 'zh'):
            lang = 'ja'

        if lang == 'ja':
            ls = 1.0 if length_scale is None else float(length_scale)
            return self._synthesize_jp(text, sid, ls, noise_scale, noise_scale_w), _SAMPLE_RATE

        ls = 1.5 if length_scale is None else float(length_scale)
        return self._synthesize_zh(text, sid, ls, noise_scale, noise_scale_w), _SAMPLE_RATE

    def _synthesize_jp(
        self,
        text: str,
        sid: int,
        length_scale: float,
        noise_scale: float,
        noise_scale_w: float,
    ) -> np.ndarray:
        # pykakasi → kana string (matches gen_audio.py:84-86).
        result = self._kakasi.convert(text)
        cleaned_text = ' '.join([i['kana'] for i in result])

        stn_tst = _get_text(cleaned_text, self.hps)
        with torch.no_grad():
            x_tst = stn_tst.to(self.device).unsqueeze(0)
            x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).to(self.device)
            sid_t = torch.LongTensor([sid]).to(self.device)
            audio = self.net_g.infer(
                x_tst, x_tst_lengths, sid=sid_t,
                noise_scale=noise_scale, noise_scale_w=noise_scale_w,
                length_scale=length_scale,
            )[0][0, 0].data.cpu().float().numpy()
        return audio

    def _synthesize_zh(
        self,
        text: str,
        sid: int,
        length_scale: float,
        noise_scale: float,
        noise_scale_w: float,
    ) -> np.ndarray:
        if self.zh_netg is None:
            self.ensure_zh_loaded()

        # ZH path keeps the raw text (matches gen_audio.py:82).
        stn_tst = _get_text(text, self.hps)
        with torch.no_grad():
            x_tst = stn_tst.to(self.device).unsqueeze(0)
            x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).to(self.device)
            sid_t = torch.LongTensor([sid]).to(self.device)
            csid = torch.LongTensor([_ZH_CLONE_SID]).to(self.device)

            # Stage 1: ZH acoustic model produces a waveform using a fixed clone speaker.
            audio = self.zh_netg.infer(
                x_tst, x_tst_lengths, sid=csid,
                noise_scale=noise_scale, noise_scale_w=noise_scale_w,
                length_scale=length_scale,
            )[0][0, 0]

            # Stage 2: JP model voice-converts that waveform to the target speaker.
            audio_norm = audio.unsqueeze(0)
            spec = spectrogram_torch(
                audio_norm, self.hps.data.filter_length,
                self.hps.data.sampling_rate, self.hps.data.hop_length,
                self.hps.data.win_length, center=False,
            )
            spec = torch.squeeze(spec, 0)
            spec_lengths = torch.LongTensor([spec.size(1)]).to(self.device)

            spec_padded = torch.FloatTensor(1, spec.size(0), spec.size(1))
            spec_padded.zero_()
            spec_padded[0, :, :spec.size(1)] = spec
            spec_padded = spec_padded.to(self.device)

            sid_src = torch.LongTensor([_ZH_SRC_SID]).to(self.device)
            audio = self.net_g.voice_conversion(
                spec_padded, spec_lengths, sid_src=sid_src, sid_tgt=sid_t,
            )[0][0, 0].data.cpu().float().numpy()
        return audio
