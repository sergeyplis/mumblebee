"""Adapter bridging `mumblebee` to the standalone `roccoro` ROCm/HIP Kokoro-82M package.

Install `roccoro` via `pip install "mumblebee[roccoro]"` (https://github.com/sergeyplis/roccoro)
and run `roccoro build && roccoro export-weights` to enable ~245x RT native HIP TTS
with zero PyTorch or ONNX Runtime at inference time.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

try:
    import roccoro as _roccoro
except ImportError:
    _roccoro = None

SAMPLE_RATE = 24_000
KOKORO_REPO = "hexgrad/Kokoro-82M"

if _roccoro is not None:
    BUILTIN_KOKORO_VOCAB = _roccoro.BUILTIN_KOKORO_VOCAB
    MAGIC_READY = _roccoro.MAGIC_READY
    MAGIC_REQ = _roccoro.MAGIC_REQ
    MAGIC_RESP = _roccoro.MAGIC_RESP
    MisakiG2P = _roccoro.MisakiG2P
    HipNativeKokoroEngine = _roccoro.KokoroEngine
    find_kokoro_hip_binary = _roccoro.find_engine_binary
    find_kokoro_hip_weights = _roccoro.find_weights
    hip_native_available = _roccoro.is_available
    load_kokoro_vocab = _roccoro.load_kokoro_vocab
    load_voice_pack = _roccoro.load_voice_pack
    phonemes_to_token_ids = _roccoro.phonemes_to_token_ids
    encode_request_frame = _roccoro.encode_request_frame
    decode_response_frame = _roccoro.decode_response_frame
else:
    MAGIC_READY = 0x4B484F4B
    MAGIC_REQ = 0x4B485251
    MAGIC_RESP = 0x4B485250

    # Minimal offline vocab fallback so CPU-only Stage 3 pronunciation auditing stays torch-free
    BUILTIN_KOKORO_VOCAB: dict[str, int] = {
        ";": 1, ":": 2, ",": 3, ".": 4, "!": 5, "?": 6,
        "\u2014": 9, "\u2026": 10, '"': 11, "(": 12, ")": 13,
        "\u201c": 14, "\u201d": 15, " ": 16, "\u0303": 17,
        "\u02a3": 18, "\u02a5": 19, "\u02a6": 20, "\u02a8": 21,
        "\u1d5d": 22, "\uab67": 23,
        "A": 24, "I": 25, "O": 31, "Q": 33, "S": 35, "T": 36, "W": 39, "Y": 41, "\u1d4a": 42,
        "a": 43, "b": 44, "c": 45, "d": 46, "e": 47, "f": 48,
        "h": 50, "i": 51, "j": 52, "k": 53, "l": 54, "m": 55,
        "n": 56, "o": 57, "p": 58, "q": 59, "r": 60, "s": 61,
        "t": 62, "u": 63, "v": 64, "w": 65, "x": 66, "y": 67, "z": 68,
        "\u0251": 69, "\u0250": 70, "\u0252": 71, "\u00e6": 72, "\u03b2": 75,
        "\u0254": 76, "\u0255": 77, "\u00e7": 78, "\u0256": 80, "\u00f0": 81,
        "\u02a4": 82, "\u0259": 83, "\u025a": 85, "\u025b": 86, "\u025c": 87,
        "\u025f": 90, "\u0261": 92, "\u0265": 99, "\u0268": 101, "\u026a": 102,
        "\u029d": 103, "\u026f": 110, "\u0270": 111, "\u014b": 112, "\u0273": 113,
        "\u0272": 114, "\u0274": 115, "\u00f8": 116, "\u0278": 118, "\u03b8": 119,
        "\u0153": 120, "\u0279": 123, "\u027e": 125, "\u027b": 126, "\u0281": 128,
        "\u027d": 129, "\u0282": 130, "\u0283": 131, "\u0288": 132, "\u02a7": 133,
        "\u028a": 135, "\u028b": 136, "\u028c": 138, "\u0263": 139, "\u0264": 140,
        "\u03c7": 142, "\u028e": 143, "\u0292": 147, "\u0294": 148, "\u02c8": 156,
        "\u02cc": 157, "\u02d0": 158, "\u02b0": 162, "\u02b2": 164, "\u2193": 169,
        "\u2192": 171, "\u2197": 172, "\u2198": 173, "\u1d7b": 177,
    }

    def find_kokoro_hip_binary() -> Path | None:
        return None

    def find_kokoro_hip_weights() -> Path | None:
        return None

    def hip_native_available() -> bool:
        return False

    def load_kokoro_vocab() -> dict[str, int]:
        try:
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(KOKORO_REPO, "config.json")
            with open(cfg_path, encoding="utf-8") as f:
                return json.load(f)["vocab"]
        except Exception:
            return dict(BUILTIN_KOKORO_VOCAB)

    def phonemes_to_token_ids(ps: str, vocab: dict[str, int]) -> list[int]:
        ids = [i for i in (vocab.get(ch) for ch in ps) if i is not None]
        if not ids:
            return []
        return [0, *ids[:510], 0]

    class MisakiG2P:
        """Lightweight fallback G2P for CPU-only pronunciation audit when `roccoro` is not installed."""

        def __init__(self, lang_code: str = "a"):
            lang = {"en-us": "a", "en-gb": "b"}.get(lang_code.lower(), lang_code.lower())
            if lang not in ("a", "b"):
                raise ValueError(f"Unsupported lang_code {lang_code!r}")
            from misaki import en, espeak

            try:
                fallback = espeak.EspeakFallback(british=(lang == "b"))
            except Exception:
                fallback = None
            self.g2p = en.G2P(trf=False, british=(lang == "b"), fallback=fallback, unk="")

        def phonemize_batch(self, text: str, split_pattern: str = r"\n+") -> list[str]:
            out: list[str] = []
            for seg in (re.split(split_pattern, text.strip()) if split_pattern else [text]):
                if not seg.strip():
                    continue
                ps, _ = self.g2p(seg)
                if ps:
                    out.append(ps[:510])
            return out

    class HipNativeKokoroEngine:  # type: ignore[no-redef]
        """Placeholder raising an actionable error when `roccoro` is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Native HIP Kokoro TTS requires the `roccoro` package. Install it with:\n"
                "  pip install \"mumblebee[roccoro]\"\n"
                "  roccoro build && roccoro export-weights\n"
                "See https://github.com/sergeyplis/roccoro"
            )
