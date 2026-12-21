"""Parallel Kokoro-82M audiobook CLI (HIP Native, ONNX CPU, Hybrid CPU+GPU, ROCm/CUDA, PyTorch).

Reads plain text or mumblebee <<<CHAPTER: ...>>> scripts, synthesizes chunks in
parallel, streams PCM directly into background ffmpeg libopus encoders with
Vorbis metadata tags, and auto-fetches cover.png.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import concurrent.futures as cf
import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING
import warnings

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import numpy as np
from tqdm import tqdm

from .cover import fetch_book_cover
from .hw import cache_dir, physical_cpu_count, process_running
from .kokoro_hip import HipNativeKokoroEngine, hip_native_available
from .pronunciation import DEFAULT_PRONUNCIATIONS, normalize_for_misaki

if TYPE_CHECKING:
    import onnxruntime as ort

MAX_CHUNK_CHARS = 500
DEFAULT_MAX_CHARS_PER_FILE = 20_000
SAMPLE_RATE = 24_000
ONNX_REPO = "onnx-community/Kokoro-82M-v1.0-ONNX"
ONNX_FILENAME = "onnx/model.onnx"

_BOOK_TITLE_RE = re.compile(r"^<<<BOOK_TITLE:\s*(.+?)\s*>>>$")
_BOOK_AUTHOR_RE = re.compile(r"^<<<BOOK_AUTHOR:\s*(.+?)\s*>>>$")
_CHAPTER_RE = re.compile(r"^<<<CHAPTER:\s*(.+?)\s*>>>$")


def parse_chaptered_book(text: str) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Parse <<<BOOK_TITLE>>>, <<<BOOK_AUTHOR>>>, and <<<CHAPTER: ...>>> markers."""
    meta: dict[str, str] = {}
    chapters: list[tuple[str, list[str]]] = []
    cur_title: str | None = None
    cur_lines: list[str] = []

    for line in text.splitlines():
        s = line.strip()
        m = _BOOK_TITLE_RE.match(s)
        if m:
            meta["title"] = m.group(1).strip()
            continue
        m = _BOOK_AUTHOR_RE.match(s)
        if m:
            meta["author"] = m.group(1).strip()
            continue
        m = _CHAPTER_RE.match(s)
        if m:
            if cur_title is not None:
                chapters.append((cur_title, cur_lines))
            cur_title = m.group(1).strip()
            cur_lines = []
            continue
        if cur_title is not None:
            cur_lines.append(line)

    if cur_title is not None:
        chapters.append((cur_title, cur_lines))

    return meta, [(t, "\n".join(ls).strip()) for t, ls in chapters if "\n".join(ls).strip()]


def slugify_chapter(title: str, max_len: int = 64) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    return (slug[:max_len].rstrip("_")) or "Chapter"


def _norm_heading(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def strip_duplicate_chapter_heading(ch_title: str, ch_body: str) -> str:
    """Remove a leading chapter heading line/paragraph if it duplicates <<<CHAPTER: ...>>>."""
    body = ch_body.strip()
    if not body or not ch_title.strip():
        return body

    variants = {_norm_heading(ch_title)}
    m = re.match(r"^(?:chapter|part|section)\s+[0-9ivxlcdm]+[\s:.\-\u2013\u2014]+(.+)$", ch_title.strip(), re.I)
    if m and _norm_heading(m.group(1)):
        variants.add(_norm_heading(m.group(1)))
    variants.discard("")
    if not variants:
        return body

    # 1. Check whether the entire first paragraph (possibly wrapped across lines) matches the title
    parts = re.split(r"\n\s*\n", body, maxsplit=1)
    if _norm_heading(parts[0]) in variants:
        return parts[1].strip() if len(parts) > 1 else ""

    # 2. Check whether the first single line matches the title (e.g. "Preface\nSometimes...")
    lines = body.splitlines()
    if lines and _norm_heading(lines[0]) in variants:
        return "\n".join(lines[1:]).lstrip("\n").strip()

    return body


def _ensure_spoken_stop(text: str) -> str:
    s = text.strip()
    if not s:
        return s
    if re.search(r'[.!?…]["\'\u201d\u2019)\]]*$', s):
        return s
    return s + "."


def _is_standalone_heading_or_attrib(para: str) -> bool:
    """Heuristic for short standalone subheadings or epigraph attributions needing a longer beat."""
    s = para.strip()
    if not s:
        return False
    words = s.split()
    if len(words) > 14:
        return False
    if s.startswith(("\u2014", "\u2013", "--", "- ")):
        return True
    if not re.search(r'[.!?…]["\'\u201d\u2019)\]]*$', s):
        return True
    return False


_PronunciationTable = Mapping[str, str | Mapping[str, str]]
_INLINE_FEATURE = re.compile(r"\[[^\[\]\n]+\]\((?P<feature>[^)\n]*)\)")
_SENTENCE_END_RE = re.compile(r"""[.!?…]+["'\u201d\u2019)\]]*(?=\s|$)""")
_NON_BREAKING_ABBREVS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no",
    "fig", "figs", "vol", "ch", "sec", "cf", "p", "pp", "al", "e.g", "i.e",
    "u.s", "u.k", "inc", "ltd", "co", "corp",
})
_CLAUSE_BREAK_RES = (
    re.compile(r"[;:]+[\"'\u201d\u2019)\]]*(?=\s)"),
    re.compile(r"[\u2014\u2013]+(?=\s|\S)"),
    re.compile(r",[\"'\u201d\u2019)\]]*(?=\s)"),
)
_WORD_SPAN = re.compile(r"\S+")
_MISAKI_PHONE_ALIASES = str.maketrans({"ɾ": "T", "ʔ": "t"})


def _iter_sentence_spans(masked: str) -> list[tuple[int, int]]:
    """Split text on sentence endings including closing quotes/parens while skipping abbreviations."""
    spans: list[tuple[int, int]] = []
    n = len(masked)
    start = 0
    for m in _SENTENCE_END_RE.finditer(masked):
        end = m.end()
        if end < n:
            token_before = masked[start : m.start()].rsplit(None, 1)
            last_word = token_before[-1] if token_before else ""
            # Check abbreviation (e.g. 'Dr.', 'e.g.', 'U.S.') or single uppercase initial ('A.')
            raw_tok = masked[m.start() - len(last_word) : m.start() + 1] if m.group(0).startswith(".") else ""
            bare = last_word.strip("(\"'“‘")
            if m.group(0) == "." and (
                bare.lower() in _NON_BREAKING_ABBREVS
                or f"{bare.lower()}." in _NON_BREAKING_ABBREVS
                or (len(bare) == 1 and bare.isupper())
                or raw_tok.lower().rstrip(".") in _NON_BREAKING_ABBREVS
            ):
                continue
        seg = masked[start:end].strip()
        if seg:
            s_off = masked.index(seg[0], start, end)
            e_off = start + len(masked[start:end].rstrip())
            spans.append((s_off, e_off))
        start = end
    if start < n:
        rem = masked[start:].strip()
        if rem:
            s_off = masked.index(rem[0], start, n)
            e_off = start + len(masked[start:].rstrip())
            spans.append((s_off, e_off))
    return spans


def _split_clause_spans(masked: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Recursively split an oversized sentence on clause boundaries before falling back to words."""
    if end - start <= max_chars:
        return [(start, end)]
    sub = masked[start:end]
    for rx in _CLAUSE_BREAK_RES:
        breaks = [start + m.end() for m in rx.finditer(sub)]
        if not breaks:
            continue
        pieces: list[tuple[int, int]] = []
        cur_s = start
        for b in breaks:
            if b > cur_s:
                pieces.append((cur_s, b))
            cur_s = b
        if cur_s < end:
            pieces.append((cur_s, end))
        if len(pieces) > 1:
            packed: list[tuple[int, int]] = []
            ps, pe = pieces[0]
            for ns, ne in pieces[1:]:
                if ne - ps <= max_chars:
                    pe = ne
                else:
                    packed.extend(_split_clause_spans(masked, ps, pe, max_chars))
                    ps, pe = ns, ne
            packed.extend(_split_clause_spans(masked, ps, pe, max_chars))
            return packed
    return [m.span() for m in _WORD_SPAN.finditer(masked, start, end)]


def trim_chunk_silence(
    wav: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    rms_threshold: float = 0.002,
    pad_ms: float = 40.0,
) -> np.ndarray:
    """Trim Kokoro's flat leading/trailing digital silence (~310ms lead + ~500ms trail per chunk)."""
    if wav.size == 0:
        return wav
    win = max(1, int(sample_rate * 0.01))  # 10ms RMS window
    n_win = wav.size // win
    if n_win < 4:
        return wav
    rms = np.sqrt(np.mean(wav[: n_win * win].reshape(n_win, win) ** 2, axis=1))
    active = np.where(rms > rms_threshold)[0]
    if active.size == 0:
        return wav[:0]
    pad = int(round(sample_rate * pad_ms / 1000.0))
    start = max(0, int(active[0]) * win - pad)
    end = min(wav.size, int(active[-1] + 1) * win + pad)
    if start == 0 and end == wav.size:
        return wav
    out = wav[start:end].copy()
    fade = min(int(round(sample_rate * 0.005)), out.size // 4)
    if fade > 0:
        if start > 0:
            out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=out.dtype)
        if end < wav.size:
            out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=out.dtype)
    return out


def _intra_paragraph_pause(phonemes: str) -> float:
    """Choose a natural micro-pause when a single paragraph spans multiple Kokoro chunks."""
    s = phonemes.rstrip().rstrip("\"'”’)]")
    if not s:
        return 0.0
    last = s[-1]
    if last in ".!?…":
        return 0.28
    if last in ",;:—–":
        return 0.10
    return 0.0


def _normalize_pron_entry(val) -> dict[str, str] | None:
    if isinstance(val, str) and val.strip():
        return {"ipa": val.strip().strip("/")}
    if isinstance(val, Mapping):
        if isinstance(val.get("ipa"), str) and val["ipa"].strip():
            return {"ipa": val["ipa"].strip().strip("/")}
        if isinstance(val.get("respell"), str) and val["respell"].strip():
            return {"respell": val["respell"].strip()}
    return None


def load_pronunciations(
    custom_path: Path | None = None,
    book_input_path: Path | None = None,
) -> dict[str, dict[str, str]]:
    """Load built-in pronunciation fixes merged with user config, sibling <book>_pronunciations.json, and --pronunciations."""
    table: dict[str, dict[str, str]] = {k: dict(v) for k, v in DEFAULT_PRONUNCIATIONS.items()}
    candidates: list[Path] = []
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    default_cfg = (Path(xdg_cfg).expanduser() if xdg_cfg else Path.home() / ".config") / "mumblebee" / "pronunciations.json"
    if default_cfg.is_file():
        candidates.append(default_cfg)
    if book_input_path is not None:
        stem_base = re.sub(r"_tts_ready$", "", book_input_path.stem)
        sibling = book_input_path.with_name(f"{stem_base}_pronunciations.json")
        if sibling.is_file() and sibling != custom_path:
            candidates.append(sibling)
    if custom_path is not None:
        candidates.append(custom_path)
    for path in candidates:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for k, v in data.items():
                if not isinstance(k, str) or not k.strip():
                    continue
                entry = _normalize_pron_entry(v)
                if entry is not None:
                    # Keep file precedence when a later file reuses an earlier spelling.
                    table.pop(k.strip(), None)
                    table[k.strip()] = entry
    return table


class _PronunciationOverrides:
    def __init__(self, pronunciations: _PronunciationTable):
        self.entries: dict[str, dict[str, str]] = {}
        spellings = []
        for phrase, value in pronunciations.items():
            spelling = " ".join(normalize_for_misaki(phrase).split())
            entry = _normalize_pron_entry(value)
            if spelling and entry is not None:
                self.entries[spelling.casefold()] = entry
                spellings.append(spelling)
        phrases = [
            r"[^\S\n]+".join(map(re.escape, phrase.split()))
            for phrase in sorted(spellings, key=len, reverse=True)
        ]
        pattern = _INLINE_FEATURE.pattern
        if phrases:
            pattern += r"|(?<!\w)(?:" + "|".join(phrases) + r")(?!\w)"
        self.pattern = re.compile(pattern, re.IGNORECASE)

    def apply(self, text: str) -> str:
        if not self.entries:
            return text

        def replace(match: re.Match[str]) -> str:
            original = match[0]
            if match["feature"] is not None:
                return original
            entry = self.entries.get(" ".join(original.casefold().split()))
            if entry is None:
                return original
            if "respell" in entry:
                return entry["respell"]
            ipa = entry["ipa"]
            if not ipa or re.search(r"[/)\r\n]", ipa) or "[" in original or "]" in original:
                raise RuntimeError(f"Invalid Kokoro pronunciation for {original!r}: {ipa!r}")
            return f"[{original}](/{ipa}/)"

        return self.pattern.sub(replace, text)


def apply_pronunciations(text: str, pronunciations: _PronunciationTable | None) -> str:
    """Apply the longest matching override once, preserving existing Misaki markup."""
    return _PronunciationOverrides(pronunciations).apply(text) if pronunciations else text


def clean_markdown(text: str) -> str:
    text = re.sub(r"\*+(.*?)\*+", r"\1", text)
    text = re.sub(r"`+(.*?)`+", r"\1", text)
    text = normalize_for_misaki(text)
    return re.sub(r"\n+", " ", text).strip()


def split_long_paragraph(
    paragraph: str, max_chars: int = MAX_CHUNK_CHARS, *, protected: re.Pattern[str] = _INLINE_FEATURE
) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]

    # Hide punctuation and spaces inside overrides while keeping offsets in the original text.
    masked = protected.sub(lambda match: "\0" * len(match[0]), paragraph)
    chunks = []
    current = ""

    for start, end in _iter_sentence_spans(masked):
        if current and end - start > max_chars:
            chunks.append(current)
            current = ""
        pieces = _split_clause_spans(masked, start, end, max_chars)
        for p_start, p_end in pieces:
            piece = paragraph[p_start:p_end].strip()
            if not piece:
                continue
            candidate = f"{current} {piece}".strip()
            if current and len(candidate) > max_chars:
                chunks.append(current)
                current = piece
            else:
                current = candidate
            if len(piece) > max_chars and "\0" in masked[p_start:p_end]:
                # A single override can exceed the soft character limit.
                chunks.append(current)
                current = ""
            while len(current) > max_chars:
                chunks.append(current[:max_chars])
                current = current[max_chars:]
    if current:
        chunks.append(current)
    return chunks


def split_text(text: str, *, protected: re.Pattern[str] = _INLINE_FEATURE) -> list[str]:
    raw_paragraphs = [clean_markdown(p) for p in text.split("\n\n") if p.strip()]
    return [chunk for paragraph in raw_paragraphs for chunk in split_long_paragraph(paragraph, protected=protected)]


def build_narration_segments(
    body_text: str,
    chapter_title: str | None = None,
    chapter_pause: float = 1.2,
    heading_pause: float = 0.7,
    paragraph_pause: float = 0.45,
    pronunciations: _PronunciationTable | _PronunciationOverrides | None = None,
    max_chunk_chars: int | None = MAX_CHUNK_CHARS,
) -> list[tuple[str, float]]:
    """Return [(chunk_text, trailing_pause_seconds), ...] preserving chapter, heading, and paragraph beats.

    Pass ``max_chunk_chars=None`` to keep whole paragraphs intact for phoneme-aware splitting
    inside Misaki G2P (preserving full spaCy POS context and clause boundaries).
    """
    if not isinstance(pronunciations, _PronunciationOverrides):
        pronunciations = _PronunciationOverrides(
            DEFAULT_PRONUNCIATIONS if pronunciations is None else pronunciations
        )
    segments: list[tuple[str, float]] = []
    if chapter_title and chapter_title.strip():
        clean_title = normalize_for_misaki(chapter_title)
        segments.append((pronunciations.apply(_ensure_spoken_stop(clean_title)), max(0.0, chapter_pause)))

    raw_paragraphs = [clean_markdown(p) for p in body_text.split("\n\n") if p.strip()]
    for p_idx, para in enumerate(raw_paragraphs):
        is_last_para = p_idx == len(raw_paragraphs) - 1
        is_heading = _is_standalone_heading_or_attrib(para)
        spoken_para = _ensure_spoken_stop(para) if is_heading else para
        sub_chunks = (
            [spoken_para]
            if max_chunk_chars is None
            else split_long_paragraph(spoken_para, max_chars=max_chunk_chars, protected=pronunciations.pattern)
        )
        pause = 0.0 if is_last_para else (max(0.0, heading_pause) if is_heading else max(0.0, paragraph_pause))
        for c_idx, chunk in enumerate(sub_chunks):
            segments.append((pronunciations.apply(chunk), pause if c_idx == len(sub_chunks) - 1 else 0.0))

    return segments


def _phonemize_checked(engine, text: str, *, check_overrides: bool) -> list[str]:
    phonemes = engine.phonemize_batch(text)
    if not check_overrides or "](/" not in text:
        return phonemes

    chunk_index = 0
    cursor = 0
    for match in _INLINE_FEATURE.finditer(text):
        feature = match["feature"]
        if not (feature.startswith("/") and feature.endswith("/")):
            continue
        expected = feature.strip("/").translate(_MISAKI_PHONE_ALIASES)
        missing = sorted(set(expected).difference(engine.vocab))
        if missing or not expected.strip():
            raise RuntimeError(f"Invalid Kokoro pronunciation {match[0]!r} (unsupported phones: {missing})")
        while chunk_index < len(phonemes):
            start = phonemes[chunk_index].find(expected, cursor)
            if start != -1:
                cursor = start + len(expected)
                break
            chunk_index += 1
            cursor = 0
        else:
            raise RuntimeError(f"Kokoro phonemizer did not preserve the pronunciation {match[0]!r}")
    return phonemes


def make_batches(paragraphs: list[str], chunks_per_file: int, max_chars_per_file: int) -> list[list[str]]:
    batches = []
    batch = []
    batch_chars = 0
    for paragraph in paragraphs:
        sep = 2 if batch else 0
        if batch and (len(batch) >= chunks_per_file or batch_chars + sep + len(paragraph) > max_chars_per_file):
            batches.append(batch)
            batch = []
            batch_chars = 0
            sep = 0
        batch.append(paragraph)
        batch_chars += sep + len(paragraph)
    if batch:
        batches.append(batch)
    return batches


def output_prefix(input_path: Path, prefix: str | None, output_dir: Path, multiple_inputs: bool) -> Path:
    book_dir = Path(output_dir) / input_path.stem
    if prefix and multiple_inputs:
        name = f"{prefix}_{input_path.stem}"
    elif prefix:
        name = prefix
    else:
        name = input_path.stem
    return book_dir / name


def build_atempo_chain(speed: float) -> str | None:
    if abs(speed - 1.0) < 1e-4:
        return None
    stages = []
    rem = speed
    while rem > 2.0:
        stages.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        stages.append("atempo=0.5")
        rem /= 0.5
    stages.append(f"atempo={rem:.6g}")
    return ",".join(stages)


def ensure_ort_model() -> Path:
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    ort_model = cache_dir() / "kokoro_v1_opt_ort.onnx"
    if ort_model.exists():
        return ort_model
    onnx_src = hf_hub_download(ONNX_REPO, ONNX_FILENAME)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = str(ort_model)
    so.intra_op_num_threads = min(4, physical_cpu_count())
    so.inter_op_num_threads = 1
    ort.InferenceSession(onnx_src, sess_options=so, providers=["CPUExecutionProvider"])
    return ort_model


def make_ort_session(model_path: Path, intra_threads: int = 1) -> ort.InferenceSession:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_mem_pattern = True
    so.enable_cpu_mem_arena = True
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.set_denormal_as_zero", "1")
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


class FastKokoroEngine:
    """Unified high-speed Kokoro engine supporting onnx, hybrid (CPU+GPU), rocm/gpu, and pytorch."""

    def __init__(self, backend: str, voice: str, workers: int, gpu_streams: int = 4, lang_code: str = "a"):
        import torch
        from huggingface_hub import hf_hub_download
        from kokoro import KPipeline

        self.torch = torch
        self.backend = backend
        self.workers = workers
        self.gpu_streams = gpu_streams
        self.voice_name = voice

        warnings.filterwarnings("ignore", message=".*weight_norm.*")
        warnings.filterwarnings("ignore", message=".*dropout option adds dropout.*")
        warnings.filterwarnings("ignore", message=".*ComplexHalf support is experimental.*")

        self.g2p_pipe = KPipeline(lang_code=lang_code, model=False, repo_id="hexgrad/Kokoro-82M")
        self.pack_cpu = self.g2p_pipe.load_voice(voice)
        self.pack_np = self.pack_cpu.numpy()

        cfg_path = hf_hub_download("hexgrad/Kokoro-82M", "config.json")
        with open(cfg_path, encoding="utf-8") as f:
            self.vocab = json.load(f)["vocab"]

        self.ort_sessions: list[ort.InferenceSession] = []
        self.gpu_pipe = None
        self.pack_gpu = None
        self.streams: list = []

        use_ort = backend in ("onnx", "hybrid")
        use_gpu = backend in ("rocm", "gpu", "hybrid", "pytorch") and torch.cuda.is_available()

        if use_gpu and getattr(torch.version, "hip", None):
            # Critical on AMD ROCm / Strix Halo: MIOpen workspace fallback stalls Kokoro's 1D convs
            torch.backends.cudnn.enabled = False

        if use_ort:
            ort_path = ensure_ort_model()
            with cf.ThreadPoolExecutor(max_workers=workers) as ex:
                self.ort_sessions = list(ex.map(lambda _: make_ort_session(ort_path, 1), range(workers)))

        if use_gpu:
            try:
                self.gpu_pipe = KPipeline(lang_code=lang_code, device="cuda", repo_id="hexgrad/Kokoro-82M")
                self.pack_gpu = self.pack_cpu.to("cuda")
                if backend in ("rocm", "gpu", "hybrid"):
                    n_streams = gpu_streams if backend == "hybrid" else max(gpu_streams, 6)
                    self.streams = [torch.cuda.Stream() for _ in range(n_streams)]
                    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                        _ = self.gpu_pipe.model("həloʊ", self.pack_gpu[4], speed=1.0)
                    torch.cuda.synchronize()
            except RuntimeError as e:
                if backend == "hybrid" and self.ort_sessions:
                    print(f"Warning: GPU init failed ({e}); continuing with ONNX CPU workers.", file=sys.stderr)
                    self.backend = "onnx"
                    self.gpu_pipe = None
                else:
                    raise
        elif backend == "pytorch":
            self.gpu_pipe = KPipeline(lang_code=lang_code, device="cpu", repo_id="hexgrad/Kokoro-82M")
            self.pack_gpu = self.pack_cpu

    def phonemize_batch(self, batch_text: str) -> list[str]:
        return [
            ps
            for _, ps, _ in self.g2p_pipe(
                batch_text, voice=self.voice_name, speed=1.0, split_pattern=r"\n+"
            )
            if ps
        ]

    def _make_ort_input(self, ps: str, model_speed: float) -> dict:
        ids = [i for i in (self.vocab.get(c) for c in ps) if i is not None]
        tokens = np.array([[0, *ids, 0]], dtype=np.int64)
        style = self.pack_np[min(len(ps) - 1, len(self.pack_np) - 1)].astype(np.float32)
        if style.ndim == 1:
            style = style[None, :]
        return {
            "input_ids": tokens,
            "style": style,
            "speed": np.array([model_speed], dtype=np.float32),
        }

    def synthesize_phonemes(
        self,
        phonemes_list: list[str],
        model_speed: float = 1.0,
        desc: str = "Synthesizing",
        show_progress: bool = True,
    ) -> list[np.ndarray]:
        torch = self.torch
        n = len(phonemes_list)
        if n == 0:
            return []

        if self.backend == "pytorch":
            results = []
            pbar = tqdm(
                total=sum(len(p) for p in phonemes_list),
                desc=desc,
                unit="ph",
                unit_scale=True,
                dynamic_ncols=True,
                disable=not show_progress,
            )
            t0 = time.perf_counter()
            done_samples = 0
            with torch.inference_mode():
                for idx, ps in enumerate(phonemes_list, 1):
                    ref_s = self.pack_gpu[min(len(ps) - 1, len(self.pack_gpu) - 1)]
                    audio = self.gpu_pipe.model(ps, ref_s, speed=model_speed)
                    arr = audio.detach().float().cpu().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio, dtype=np.float32)
                    results.append(arr)
                    done_samples += len(arr)
                    pbar.update(len(ps))
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    audio_s = done_samples / SAMPLE_RATE
                    pbar.set_postfix_str(f"{idx}/{n} ch, {audio_s/60:.1f}m, {audio_s/elapsed:.1f}x RT", refresh=False)
            pbar.close()
            return results

        lengths = [len(p) for p in phonemes_list]
        order = sorted(range(n), key=lambda i: -lengths[i])
        work_q: queue.Queue[int] = queue.Queue()
        for idx in order:
            work_q.put(idx)

        ort_inputs = [self._make_ort_input(ps, model_speed) for ps in phonemes_list] if self.ort_sessions else None
        results: list[np.ndarray | None] = [None] * n
        prog_lock = threading.Lock()
        done_chunks = 0
        done_samples = 0
        t0 = time.perf_counter()

        pbar = tqdm(
            total=sum(lengths),
            desc=desc,
            unit="ph",
            unit_scale=True,
            dynamic_ncols=True,
            disable=not show_progress,
        )

        def report(idx: int, arr: np.ndarray):
            nonlocal done_chunks, done_samples
            results[idx] = arr
            if show_progress:
                with prog_lock:
                    done_chunks += 1
                    done_samples += len(arr)
                    pbar.update(lengths[idx])
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    audio_s = done_samples / SAMPLE_RATE
                    pbar.set_postfix_str(
                        f"{done_chunks}/{n} ch, {audio_s/60:.1f}m, {audio_s/elapsed:.1f}x RT",
                        refresh=False,
                    )

        def cpu_worker(sess: ort.InferenceSession):
            while True:
                try:
                    idx = work_q.get_nowait()
                except queue.Empty:
                    break
                arr = sess.run(None, ort_inputs[idx])[0].squeeze().astype(np.float32, copy=False)
                report(idx, arr)

        def gpu_worker(stream):
            with torch.inference_mode(), torch.cuda.stream(stream):
                while True:
                    try:
                        idx = work_q.get_nowait()
                    except queue.Empty:
                        break
                    ps = phonemes_list[idx]
                    ref_s = self.pack_gpu[min(len(ps) - 1, len(self.pack_gpu) - 1)]
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        audio = self.gpu_pipe.model(ps, ref_s, speed=model_speed)
                    arr = audio.detach().float().cpu().numpy()
                    report(idx, arr)

        try:
            active_cpu = min(len(self.ort_sessions), n) if self.backend in ("onnx", "hybrid") else 0
            active_gpu = min(len(self.streams), n) if self.backend in ("rocm", "gpu", "hybrid") and self.gpu_pipe else 0
            with cf.ThreadPoolExecutor(max_workers=max(1, active_cpu + active_gpu)) as ex:
                futs = [ex.submit(cpu_worker, s) for s in self.ort_sessions[:active_cpu]]
                futs += [ex.submit(gpu_worker, st) for st in self.streams[:active_gpu]]
                for f in futs:
                    f.result()
            if active_gpu > 0:
                torch.cuda.synchronize()
        finally:
            pbar.close()

        return results


def encode_opus_streaming(
    waves: list[np.ndarray],
    destination: Path,
    speed: float,
    bitrate: str,
    metadata: dict[str, str],
    pauses: list[float] | None = None,
    lead_in: float = 0.25,
):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".opus.tmp",
            delete=False,
        ) as tf:
            tmp_path = Path(tf.name)

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
        ]
        atempo = build_atempo_chain(speed)
        if atempo:
            cmd += ["-filter:a", atempo]
        cmd += [
            "-c:a", "libopus",
            "-b:a", bitrate,
            "-vbr", "on",
            "-compression_level", "10",
            "-application", "voip",
            "-ar", str(SAMPLE_RATE),
        ]
        for key, val in metadata.items():
            if val:
                cmd += ["-metadata", f"{key}={val}"]
        cmd += ["-f", "opus", str(tmp_path)]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            if lead_in > 0:
                proc.stdin.write(b"\x00\x00" * int(round(lead_in * SAMPLE_RATE)))
            for idx, w in enumerate(waves):
                if w.size > 0:
                    pcm16 = np.clip(w * 32767.0, -32768, 32767).astype(np.int16)
                    proc.stdin.write(pcm16.tobytes())
                if pauses and idx < len(pauses) and pauses[idx] > 0:
                    proc.stdin.write(b"\x00\x00" * int(round(pauses[idx] * SAMPLE_RATE)))
        finally:
            proc.stdin.close()
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (exit {ret}): {stderr_data.strip()}")
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise RuntimeError("ffmpeg did not create a valid Opus file")

        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def convert_book(input_path: Path, args, multiple_inputs: bool, engine: FastKokoroEngine) -> bool:
    try:
        raw_lines = input_path.read_text(encoding="utf-8").splitlines(keepends=True)
        if args.lines:
            start_s, end_s = args.lines.split(":")
            start = max(1, int(start_s)) - 1 if start_s else 0
            end = int(end_s) if end_s else len(raw_lines)
            raw_lines = raw_lines[start:end]
        text = "".join(raw_lines)
    except (OSError, UnicodeError) as error:
        print(f"Error reading {input_path}: {error}", file=sys.stderr)
        return False

    book_meta, chapter_entries = parse_chaptered_book(text)
    use_chapters = bool(chapter_entries) and (args.by_chapter or not args.no_chapters)
    pronunciations = _PronunciationOverrides(load_pronunciations(args.pronunciations, book_input_path=input_path))
    check_overrides = args.lang.lower() in {"a", "b", "en-us", "en-gb"}

    book_title = args.title or book_meta.get("title") or input_path.stem
    album_name = args.album or book_meta.get("title") or input_path.stem
    artist_name = args.artist or book_meta.get("author") or ""

    if use_chapters:
        book_dir = Path(args.output_dir) / slugify_chapter(args.prefix or album_name, max_len=80)
        book_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[tuple[Path, str, str | None, str, int, int]] = []
        total_parts = len(chapter_entries)
        for idx, (ch_title, ch_body) in enumerate(chapter_entries, start=1):
            clean_body = strip_duplicate_chapter_heading(ch_title, ch_body)
            out_file = book_dir / f"{idx:02d}_{slugify_chapter(ch_title)}.opus"
            jobs.append((out_file, ch_title, ch_title, clean_body, idx, total_parts))
        print(
            f"\n{input_path}: {total_parts} chapter(s) ('{album_name}'"
            + (f" by {artist_name}" if artist_name else "")
            + f") -> {book_dir} [backend={engine.backend}, voice={args.voice}]"
        )
    else:
        paragraphs = split_text(text, protected=pronunciations.pattern)
        if not paragraphs:
            print(f"Error: {input_path} contains no readable text.", file=sys.stderr)
            return False
        prefix = output_prefix(input_path, args.prefix, args.output_dir, multiple_inputs)
        book_dir = prefix.parent
        book_dir.mkdir(parents=True, exist_ok=True)
        batches = make_batches(paragraphs, args.chunks_per_file, args.max_chars_per_file)
        total_parts = len(batches)
        jobs = [
            (
                Path(f"{prefix}_Part_{idx:03d}.opus"),
                f"{book_title} - Part {idx:03d}",
                None,
                "\n\n".join(batch),
                idx,
                total_parts,
            )
            for idx, batch in enumerate(batches, start=1)
        ]
        print(
            f"\n{input_path}: {len(paragraphs)} logical paragraphs across {total_parts} output part(s) "
            f"[backend={engine.backend}, voice={args.voice}]"
        )

    if not args.no_cover:
        cover_path = book_dir / "cover.png"
        if not cover_path.is_file():
            try:
                stem_base = re.sub(r"_tts_ready$", "", input_path.stem)
                epub_cand = input_path.with_name(f"{stem_base}.epub")
                pdf_cand = input_path.with_name(f"{stem_base}.pdf")
                ok, info = fetch_book_cover(
                    title=album_name,
                    output_path=cover_path,
                    author=artist_name,
                    epub_source=epub_cand if epub_cand.is_file() else None,
                    pdf_fallback=pdf_cand if pdf_cand.is_file() else None,
                )
                print(f"Cover saved: {cover_path} ({info})" if ok else f"Cover lookup skipped ({info})", flush=True)
            except Exception as exc:
                print(f"Cover lookup skipped ({exc})", flush=True)

    t_book0 = time.perf_counter()
    total_audio_s = 0.0

    # Filter already-completed chapters (resume) and schedule longest chapters first
    # so slow single-threaded ffmpeg Opus encodes finish well before the last GPU chapter.
    pending_jobs = []
    for job in jobs:
        out_file = job[0]
        if args.resume and out_file.is_file() and out_file.stat().st_size > 0:
            print(f"Skipping existing {out_file}")
            continue
        pending_jobs.append(job)
    if len(pending_jobs) > 2:
        pending_jobs.sort(key=lambda j: -len(j[3]))

    def _phonemize_job(job_tuple):
        _, _, spoken_heading, part_text, _, _ = job_tuple
        segments = build_narration_segments(
            part_text,
            chapter_title=spoken_heading,
            chapter_pause=args.chapter_pause,
            heading_pause=args.heading_pause,
            paragraph_pause=args.paragraph_pause,
            pronunciations=pronunciations,
            max_chunk_chars=None,
        )
        phonemes_list: list[str] = []
        pauses_list: list[float] = []
        for chunk_text, pause_after in segments:
            sub_ps = _phonemize_checked(engine, chunk_text, check_overrides=check_overrides)
            for s_idx, ps in enumerate(sub_ps):
                phonemes_list.append(ps)
                if s_idx == len(sub_ps) - 1:
                    pauses_list.append(pause_after)
                else:
                    pauses_list.append(_intra_paragraph_pause(ps))
        return phonemes_list, pauses_list

    enc_workers = min(8, max(2, physical_cpu_count()))
    encode_futures: list[tuple[Path, cf.Future]] = []
    use_g2p_prefetch = getattr(engine, "backend", None) == "hip-native" and len(pending_jobs) > 1
    with cf.ThreadPoolExecutor(max_workers=enc_workers) as enc_pool, cf.ThreadPoolExecutor(max_workers=1) as g2p_pool:
        next_g2p_fut = g2p_pool.submit(_phonemize_job, pending_jobs[0]) if (use_g2p_prefetch and pending_jobs) else None
        for j_idx, job in enumerate(pending_jobs):
            out_file, part_title, spoken_heading, part_text, part_idx, part_total = job
            try:
                if next_g2p_fut is not None:
                    phonemes_list, pauses_list = next_g2p_fut.result()
                    next_g2p_fut = (
                        g2p_pool.submit(_phonemize_job, pending_jobs[j_idx + 1])
                        if j_idx + 1 < len(pending_jobs)
                        else None
                    )
                else:
                    phonemes_list, pauses_list = _phonemize_job(job)
                if not phonemes_list:
                    print(f"Warning: skipping empty section '{part_title}'", file=sys.stderr)
                    continue

                short_label = part_title if len(part_title) <= 28 else part_title[:25] + "..."
                waves = [trim_chunk_silence(w) for w in engine.synthesize_phonemes(
                    phonemes_list,
                    model_speed=args.model_speed,
                    desc=f"[{part_idx}/{part_total}] {short_label}",
                    show_progress=not args.no_progress,
                )]
                total_audio_s += (
                    sum(len(w) for w in waves) / SAMPLE_RATE
                    + sum(pauses_list)
                    + max(0.0, args.lead_in)
                )

                metadata = {
                    "title": part_title,
                    "artist": artist_name,
                    "album": album_name,
                    "track": f"{part_idx}/{part_total}",
                    "genre": args.genre or "Audiobook",
                    "comment": f"Generated by Kokoro-82M (voice={args.voice}, speed={args.speed:g})",
                }
                fut = enc_pool.submit(
                    encode_opus_streaming,
                    waves,
                    out_file,
                    args.speed,
                    args.bitrate,
                    metadata,
                    pauses_list,
                    args.lead_in,
                )
                encode_futures.append((out_file, fut))

                # Reap any already-finished encodes immediately; only block if all workers are full
                still_running: list[tuple[Path, cf.Future]] = []
                for p_done, f_done in encode_futures:
                    if f_done.done():
                        f_done.result()
                        print(f"Saved {p_done} ({p_done.stat().st_size / (1024 * 1024):.2f} MB)")
                    else:
                        still_running.append((p_done, f_done))
                encode_futures = still_running
                while len(encode_futures) >= enc_workers:
                    done_path, done_fut = encode_futures.pop(0)
                    done_fut.result()
                    print(f"Saved {done_path} ({done_path.stat().st_size / (1024 * 1024):.2f} MB)")
            except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                print(f"Error converting {input_path}, part {part_idx} ({part_title}): {error}", file=sys.stderr)
                return False

        for done_path, done_fut in encode_futures:
            try:
                done_fut.result()
                print(f"Saved {done_path} ({done_path.stat().st_size / (1024 * 1024):.2f} MB)")
            except Exception as error:
                print(f"Error encoding {done_path}: {error}", file=sys.stderr)
                return False

    wall = time.perf_counter() - t_book0
    if total_audio_s > 0:
        print(
            f"Finished {input_path.name}: {total_audio_s/60:.2f}m raw audio "
            f"({total_audio_s/args.speed/60:.2f}m at {args.speed:g}x) in {wall:.2f}s "
            f"({total_audio_s/wall:.1f}x real-time end-to-end)"
        )
    return True


def parse_args(argv: list[str] | None = None, prog: str | None = None):
    default_workers = physical_cpu_count()
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Convert text books (plain or <<<CHAPTER>>> marked) to tagged Opus audiobooks with Kokoro-82M.",
    )
    parser.add_argument("--input", required=True, nargs="+", type=Path, help="one or more input TXT files")
    parser.add_argument("--lines", help="optional 1-based line range START:END for excerpts")
    parser.add_argument("--voice", default="af_heart", help="Kokoro voice name (default: af_heart)")
    parser.add_argument("--lang", default="a", help="Kokoro language code (default: a = American English)")
    parser.add_argument(
        "--backend",
        choices=("auto", "roccoro", "hip-native", "hybrid", "onnx", "rocm", "gpu", "pytorch"),
        default="auto",
        help="inference backend: auto (roccoro/hip-native when available, else onnx CPU when llama-server is running, hybrid otherwise), roccoro/hip-native, hybrid, onnx, rocm/gpu, pytorch",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="device override")
    parser.add_argument("--by-chapter", action="store_true", help="output one Opus file per <<<CHAPTER: ...>>> section (auto-enabled when markers exist)")
    parser.add_argument("--no-chapters", action="store_true", help="ignore <<<CHAPTER: ...>>> markers and split by size instead")
    parser.add_argument("--workers", type=int, default=default_workers, help=f"ONNX CPU worker threads (default: {default_workers} physical cores)")
    parser.add_argument("--gpu-streams", type=int, default=4, help="concurrent GPU streams in hybrid/gpu mode (default: 4)")
    parser.add_argument("--chunks-per-file", type=int, default=100, help="max logical paragraphs per part (default: 100)")
    parser.add_argument("--max-chars-per-file", type=int, default=DEFAULT_MAX_CHARS_PER_FILE, help="max chars per part (default: 20000)")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed via ffmpeg atempo (default: 1.0)")
    parser.add_argument("--model-speed", type=float, default=1.0, help="native Kokoro model speed (default: 1.0)")
    parser.add_argument("--chapter-pause", type=float, default=1.2, help="silence in seconds after chapter titles (default: 1.2)")
    parser.add_argument("--heading-pause", type=float, default=0.7, help="silence in seconds after standalone headings/epigraph attributions (default: 0.7)")
    parser.add_argument("--paragraph-pause", type=float, default=0.45, help="silence in seconds between paragraphs (default: 0.45)")
    parser.add_argument("--lead-in", type=float, default=0.25, help="leading silence in seconds at the start of each audio file (default: 0.25)")
    parser.add_argument("--pronunciations", type=Path, help="optional JSON map of {\"Phrase\": \"IPA\"} pronunciation overrides (merged with built-ins & ~/.config/mumblebee/pronunciations.json)")
    parser.add_argument("--bitrate", default="32k", help="Opus bitrate (default: 32k; e.g. 24k, 32k, 48k)")
    parser.add_argument("--prefix", help="output filename/directory prefix")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="output directory (default: current directory)")
    parser.add_argument("--resume", action="store_true", help="skip non-empty output parts that already exist")
    parser.add_argument("--title", help="base title tag (default: <<<BOOK_TITLE>>> or input filename stem)")
    parser.add_argument("--artist", help="artist / author tag (default: <<<BOOK_AUTHOR>>>)")
    parser.add_argument("--album", help="album / book title tag (default: <<<BOOK_TITLE>>> or input filename stem)")
    parser.add_argument("--genre", default="Audiobook", help="genre tag (default: Audiobook)")
    parser.add_argument("--no-cover", action="store_true", help="do not auto-fetch cover.png")
    parser.add_argument("--no-progress", action="store_true", help="disable tqdm progress bars")
    args = parser.parse_args(argv)

    if args.chunks_per_file < 1 or args.max_chars_per_file < 1:
        parser.error("--chunks-per-file and --max-chars-per-file must be >= 1")
    if not 0.5 <= args.speed <= 100:
        parser.error("--speed must be between 0.5 and 100 for ffmpeg atempo")
    missing = [path for path in args.input if not path.is_file()]
    if missing:
        parser.error("input file not found: " + ", ".join(map(os.fspath, missing)))
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg was not found on PATH")
    return args


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    args = parse_args(argv=argv, prog=prog)
    backend = args.backend
    if backend == "roccoro":
        backend = "hip-native"
    if backend == "auto" and args.device != "cpu" and hip_native_available():
        backend = "hip-native"

    t_init0 = time.perf_counter()
    if backend == "hip-native":
        print(f"Initializing Kokoro [backend=hip-native (roccoro), voice={args.voice}]...")
        try:
            engine = HipNativeKokoroEngine(
                voice=args.voice,
                lang_code=args.lang,
            )
        except Exception as error:
            print(f"Error initializing Kokoro hip-native: {error}", file=sys.stderr)
            return 2
    else:
        import torch

        if backend == "auto":
            if args.device == "cpu" or not torch.cuda.is_available() or process_running("llama-server"):
                backend = "onnx"
            else:
                backend = "hybrid"
        elif backend in ("rocm", "gpu", "hybrid") and not torch.cuda.is_available():
            print("Warning: GPU not detected; falling back to onnx CPU backend.", file=sys.stderr)
            backend = "onnx"

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
        print(f"Initializing Kokoro [backend={backend}, workers={args.workers}, gpu={gpu_name}]...")
        try:
            engine = FastKokoroEngine(
                backend=backend,
                voice=args.voice,
                workers=args.workers,
                gpu_streams=args.gpu_streams,
                lang_code=args.lang,
            )
        except Exception as error:
            print(f"Error initializing Kokoro: {error}", file=sys.stderr)
            return 2

    print(f"Engine ready in {time.perf_counter() - t_init0:.2f}s (active backend: {engine.backend})")

    multiple_inputs = len(args.input) > 1
    try:
        failed = [p for p in args.input if not convert_book(p, args, multiple_inputs, engine)]
    finally:
        if hasattr(engine, "close"):
            engine.close()
    if failed:
        print("\nFailed books: " + ", ".join(map(os.fspath, failed)), file=sys.stderr)
        return 1
    print(f"\nConverted {len(args.input)} book(s) successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
