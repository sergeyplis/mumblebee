"""Torch-free Misaki G2P + persistent native HIP Kokoro-82M backend (`--backend hip-native`).

Communicates with the standalone C++/HIP `kokoro_hip_cli` binary over a compact
binary stdin/stdout protocol, eliminating `torch`, `onnxruntime`, and
`transformers` at inference time while preserving identical Misaki pronunciation
and FP32-parity durations.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time
import zipfile

import numpy as np
from tqdm import tqdm

from .hw import cache_dir

SAMPLE_RATE = 24_000
KOKORO_REPO = "hexgrad/Kokoro-82M"

MAGIC_READY = 0x4B484F4B  # "KHOK"
MAGIC_REQ = 0x4B485251    # "KHRQ"
MAGIC_RESP = 0x4B485250   # "KHRP"

# Exact Kokoro-82M vocab (from hexgrad/Kokoro-82M config.json) as offline fallback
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


def _repo_native_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "native" / "kokoro_hip"


def find_kokoro_hip_binary() -> Path | None:
    """Locate the compiled `kokoro_hip_cli` binary without machine-specific paths."""
    env_bin = os.environ.get("MUMBLEBEE_KOKORO_HIP_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    for cand in (
        _repo_native_dir() / "kokoro_hip_cli",
        cache_dir() / "kokoro_hip_cli",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("kokoro_hip_cli")
    return Path(found) if found else None


def find_kokoro_hip_weights() -> Path | None:
    """Locate the exported `kokoro_v1_fp32.khip` weight bundle."""
    env_w = os.environ.get("MUMBLEBEE_KOKORO_HIP_WEIGHTS")
    if env_w:
        p = Path(env_w).expanduser()
        if p.is_file():
            return p
    for cand in (
        cache_dir() / "kokoro_v1_fp32.khip",
        _repo_native_dir() / "kokoro_v1_fp32.khip",
    ):
        if cand.is_file():
            return cand
    return None


def hip_native_available() -> bool:
    """Return True when ROCm `/dev/kfd`, `kokoro_hip_cli`, and `.khip` weights are all present."""
    return (
        Path("/dev/kfd").exists()
        and find_kokoro_hip_binary() is not None
        and find_kokoro_hip_weights() is not None
    )


def load_kokoro_vocab() -> dict[str, int]:
    """Load Kokoro vocab from HF cache when available, falling back to the exact built-in map."""
    try:
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(KOKORO_REPO, "config.json")
        with open(cfg_path, encoding="utf-8") as f:
            return json.load(f)["vocab"]
    except Exception:
        return dict(BUILTIN_KOKORO_VOCAB)


def _load_single_voice_np(voice: str) -> np.ndarray:
    """Load a Kokoro voice pack as float32 [510, 256] without importing torch."""
    vpath = Path(voice).expanduser()
    if vpath.is_file():
        if vpath.suffix == ".bin":
            arr = np.fromfile(vpath, dtype=np.float32)
            return arr.reshape(-1, 256)
        if vpath.suffix == ".pt":
            return _read_pt_tensor_no_torch(vpath)

    cached_bin = cache_dir() / "voices" / f"{voice}.bin"
    if cached_bin.is_file():
        return np.fromfile(cached_bin, dtype=np.float32).reshape(-1, 256)

    from huggingface_hub import hf_hub_download

    pt_path = Path(hf_hub_download(KOKORO_REPO, f"voices/{voice}.pt"))
    arr = _read_pt_tensor_no_torch(pt_path)
    try:
        cached_bin.parent.mkdir(parents=True, exist_ok=True)
        arr.astype(np.float32, copy=False).tofile(cached_bin)
    except OSError:
        pass
    return arr


def _read_pt_tensor_no_torch(pt_path: Path) -> np.ndarray:
    """Read a single-tensor PyTorch `.pt` zip archive directly with stdlib `zipfile` + NumPy."""
    with zipfile.ZipFile(pt_path, "r") as zf:
        data_entries = [n for n in zf.namelist() if "/data/" in n]
        if not data_entries:
            raise ValueError(f"No tensor data found in PyTorch archive {pt_path}")
        raw = zf.read(data_entries[0])
    arr = np.frombuffer(raw, dtype="<f4").copy()
    if arr.size % 256 != 0:
        raise ValueError(f"Unexpected voice tensor size {arr.size} in {pt_path}")
    return arr.reshape(-1, 256)


def load_voice_pack(voice: str) -> np.ndarray:
    """Load single or comma-blended Kokoro voice pack as float32 [N, 256] without torch."""
    parts = [v.strip() for v in voice.split(",") if v.strip()]
    if not parts:
        raise ValueError("Voice name cannot be empty")
    packs = [_load_single_voice_np(p) for p in parts]
    if len(packs) == 1:
        return packs[0]
    min_rows = min(p.shape[0] for p in packs)
    return np.mean([p[:min_rows] for p in packs], axis=0).astype(np.float32)


def phonemes_to_token_ids(ps: str, vocab: dict[str, int]) -> list[int]:
    """Map a Kokoro phoneme string to padded [0, ..., 0] token IDs."""
    ids = [i for i in (vocab.get(ch) for ch in ps) if i is not None]
    if not ids:
        return []
    if len(ids) > 510:
        ids = ids[:510]
    return [0, *ids, 0]


class MisakiG2P:
    """Lightweight Misaki G2P wrapper matching Kokoro KPipeline tokenization without torch."""

    def __init__(self, lang_code: str = "a"):
        lang = lang_code.lower()
        aliases = {"en-us": "a", "en-gb": "b"}
        lang = aliases.get(lang, lang)
        self.lang_code = lang
        if lang in ("a", "b"):
            from misaki import en, espeak

            try:
                fallback = espeak.EspeakFallback(british=(lang == "b"))
            except Exception:
                fallback = None
            self.g2p = en.G2P(trf=False, british=(lang == "b"), fallback=fallback, unk="")
        else:
            raise ValueError(
                f"MisakiG2P currently supports English lang codes ('a', 'b'); got {lang_code!r}"
            )

    @staticmethod
    def _tokens_to_ps(tokens) -> str:
        return "".join((t.phonemes or "") + (" " if t.whitespace else "") for t in tokens).strip()

    @classmethod
    def _waterfall_last(cls, tokens, next_count: int) -> int:
        waterfall = ("!.?\u2026", ":;", ",\u2014")
        bumps = (")", "\u201d")
        for w in waterfall:
            wset = set(w)
            z = next((i for i, t in reversed(list(enumerate(tokens))) if t.phonemes in wset), None)
            if z is None:
                continue
            z += 1
            if z < len(tokens) and tokens[z].phonemes in bumps:
                z += 1
            if next_count - len(cls._tokens_to_ps(tokens[:z])) <= 510:
                return z
        return len(tokens)

    def _en_tokenize(self, tokens) -> list[str]:
        out: list[str] = []
        tks = []
        pcount = 0
        for t in tokens:
            t.phonemes = "" if t.phonemes is None else t.phonemes
            next_ps = t.phonemes + (" " if t.whitespace else "")
            next_pcount = pcount + len(next_ps.rstrip())
            if next_pcount > 510 and tks:
                z = self._waterfall_last(tks, next_pcount)
                ps = self._tokens_to_ps(tks[:z])
                if ps:
                    out.append(ps[:510])
                tks = tks[z:]
                pcount = len(self._tokens_to_ps(tks))
                if not tks:
                    next_ps = next_ps.lstrip()
            tks.append(t)
            pcount += len(next_ps)
        if tks:
            ps = self._tokens_to_ps(tks)
            if ps:
                out.append(ps[:510])
        return out

    def phonemize_batch(self, text: str, split_pattern: str = r"\n+") -> list[str]:
        segments = re.split(split_pattern, text.strip()) if split_pattern else [text]
        phonemes: list[str] = []
        for seg in segments:
            if not seg.strip():
                continue
            _, tokens = self.g2p(seg)
            phonemes.extend(self._en_tokenize(tokens))
        return phonemes


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF from kokoro_hip_cli (wanted {nbytes} bytes, got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def encode_request_frame(
    token_seqs: list[list[int]],
    styles: list[np.ndarray],
    speed: float,
    max_batch: int = 32,
    base_seed: int = 12345,
) -> bytes:
    """Serialize a batch request frame for `kokoro_hip_cli`."""
    parts = [struct.pack("<IIfI", MAGIC_REQ, len(token_seqs), float(speed), int(max_batch))]
    for idx, (ids, style) in enumerate(zip(token_seqs, styles)):
        s_arr = np.asarray(style, dtype="<f4").reshape(256)
        t_arr = np.asarray(ids, dtype="<i4")
        parts.append(struct.pack("<IQ", len(ids), base_seed + idx))
        parts.append(s_arr.tobytes())
        parts.append(t_arr.tobytes())
    return b"".join(parts)


def decode_response_frame(stream) -> list[np.ndarray]:
    """Read a binary response frame from `kokoro_hip_cli`."""
    hdr = _read_exact(stream, 8)
    magic, num_chunks = struct.unpack("<II", hdr)
    if magic != MAGIC_RESP:
        raise RuntimeError(f"Invalid response magic from kokoro_hip_cli: 0x{magic:08x}")
    waves: list[np.ndarray] = []
    for _ in range(num_chunks):
        (n_samples,) = struct.unpack("<I", _read_exact(stream, 4))
        raw = _read_exact(stream, n_samples * 4) if n_samples > 0 else b""
        waves.append(np.frombuffer(raw, dtype="<f4").copy())
    return waves


class HipNativeKokoroEngine:
    """Persistent native HIP Kokoro-82M engine (`--backend hip-native`)."""

    def __init__(
        self,
        voice: str,
        lang_code: str = "a",
        binary_path: Path | None = None,
        weights_path: Path | None = None,
        arena_mb: int = 448,
        max_batch: int = 32,
        wave_size: int = 64,
    ):
        self.backend = "hip-native"
        self.voice_name = voice
        self.max_batch = max_batch
        self.wave_size = max(max_batch, wave_size)

        bin_p = binary_path or find_kokoro_hip_binary()
        if bin_p is None:
            raise FileNotFoundError(
                "kokoro_hip_cli binary not found. Build it with `make -C native/kokoro_hip` "
                "or set MUMBLEBEE_KOKORO_HIP_BIN."
            )
        w_p = weights_path or find_kokoro_hip_weights()
        if w_p is None:
            raise FileNotFoundError(
                "kokoro_v1_fp32.khip weights not found. Export them with "
                "`python native/kokoro_hip/export_weights.py --out ~/.cache/mumblebee/kokoro_v1_fp32.khip` "
                "or set MUMBLEBEE_KOKORO_HIP_WEIGHTS."
            )

        self.binary_path = bin_p
        self.weights_path = w_p
        self.vocab = load_kokoro_vocab()
        self.pack_np = load_voice_pack(voice)
        self.g2p = MisakiG2P(lang_code=lang_code)
        self._seed_counter = 12345

        cmd = [
            str(bin_p),
            "--weights", str(w_p),
            "--arena-mb", str(arena_mb),
            "--max-batch", str(max_batch),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        atexit.register(self.close)
        try:
            ready_bytes = _read_exact(self._proc.stdout, 4)
            (magic,) = struct.unpack("<I", ready_bytes)
            if magic != MAGIC_READY:
                raise RuntimeError(f"Unexpected ready magic 0x{magic:08x}")
        except Exception as exc:
            err = ""
            if self._proc.stderr is not None:
                try:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
            self.close()
            raise RuntimeError(f"kokoro_hip_cli failed to start: {exc}" + (f"\n{err}" if err else "")) from exc

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        self._proc = None
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(struct.pack("<IIfI", MAGIC_REQ, 0, 1.0, 0))
                    proc.stdin.flush()
                except OSError:
                    pass
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
        finally:
            for s in (proc.stdout, proc.stderr):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def __enter__(self) -> HipNativeKokoroEngine:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def phonemize_batch(self, batch_text: str) -> list[str]:
        return self.g2p.phonemize_batch(batch_text)

    def synthesize_phonemes(
        self,
        phonemes_list: list[str],
        model_speed: float = 1.0,
        desc: str = "Synthesizing",
        show_progress: bool = True,
    ) -> list[np.ndarray]:
        n = len(phonemes_list)
        if n == 0:
            return []
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("kokoro_hip_cli worker is not running")

        lengths = [len(p) for p in phonemes_list]
        results: list[np.ndarray] = [np.zeros(0, dtype=np.float32) for _ in range(n)]

        # Collect non-empty tokenized requests
        valid_indices: list[int] = []
        valid_ids: list[list[int]] = []
        valid_styles: list[np.ndarray] = []
        max_row = self.pack_np.shape[0] - 1
        for i, ps in enumerate(phonemes_list):
            ids = phonemes_to_token_ids(ps, self.vocab)
            if not ids:
                continue
            row = min(max(len(ps) - 1, 0), max_row)
            valid_indices.append(i)
            valid_ids.append(ids)
            valid_styles.append(self.pack_np[row])

        pbar = tqdm(
            total=sum(lengths),
            desc=desc,
            unit="ph",
            unit_scale=True,
            dynamic_ncols=True,
            disable=not show_progress,
        )
        t0 = time.perf_counter()
        done_chunks = 0
        done_samples = 0
        try:
            assert self._proc.stdin is not None and self._proc.stdout is not None
            for start in range(0, len(valid_indices), self.wave_size):
                end = min(start + self.wave_size, len(valid_indices))
                frame = encode_request_frame(
                    valid_ids[start:end],
                    valid_styles[start:end],
                    speed=model_speed,
                    max_batch=self.max_batch,
                    base_seed=self._seed_counter,
                )
                self._seed_counter += (end - start)
                self._proc.stdin.write(frame)
                self._proc.stdin.flush()
                waves = decode_response_frame(self._proc.stdout)
                for idx, arr in zip(valid_indices[start:end], waves):
                    results[idx] = arr
                    done_chunks += 1
                    done_samples += len(arr)
                    pbar.update(lengths[idx])
                if show_progress:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    audio_s = done_samples / SAMPLE_RATE
                    pbar.set_postfix_str(
                        f"{done_chunks}/{n} ch, {audio_s/60:.1f}m, {audio_s/elapsed:.1f}x RT",
                        refresh=False,
                    )
        finally:
            pbar.close()

        return results
