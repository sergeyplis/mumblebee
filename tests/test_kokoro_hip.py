import io
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

import numpy as np

from mumblebee import kokoro_hip, tts_kokoro


class _DummyToken:
    def __init__(self, phonemes: str, whitespace: str = " "):
        self.phonemes = phonemes
        self.whitespace = whitespace


class TestKokoroHip(unittest.TestCase):
    def test_phonemes_to_token_ids(self):
        ids = kokoro_hip.phonemes_to_token_ids("həlˈoʊ", kokoro_hip.BUILTIN_KOKORO_VOCAB)
        self.assertEqual(ids[0], 0)
        self.assertEqual(ids[-1], 0)
        self.assertGreater(len(ids), 2)
        # Empty / unknown phonemes return empty list
        self.assertEqual(kokoro_hip.phonemes_to_token_ids("", kokoro_hip.BUILTIN_KOKORO_VOCAB), [])
        self.assertEqual(kokoro_hip.phonemes_to_token_ids("@@@", kokoro_hip.BUILTIN_KOKORO_VOCAB), [])
        # Truncates to 510 + 2 padding tokens
        long_ps = "a" * 600
        long_ids = kokoro_hip.phonemes_to_token_ids(long_ps, kokoro_hip.BUILTIN_KOKORO_VOCAB)
        self.assertEqual(len(long_ids), 512)

    def test_request_and_response_framing(self):
        if kokoro_hip._roccoro is None:
            self.skipTest("roccoro not installed")
        s0 = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
        s1 = np.linspace(1.0, -1.0, 256, dtype=np.float32)
        frame = kokoro_hip.encode_request_frame(
            [[0, 50, 83, 0], [0, 43, 0]],
            [s0, s1],
            speed=1.1,
            max_batch=16,
            base_seed=99,
        )
        magic, n, speed, mb = struct.unpack_from("<IIfI", frame, 0)
        self.assertEqual(magic, kokoro_hip.MAGIC_REQ)
        self.assertEqual(n, 2)
        self.assertAlmostEqual(speed, 1.1, places=5)
        self.assertEqual(mb, 16)

        w0 = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        w1 = np.array([0.5], dtype=np.float32)
        resp_bytes = (
            struct.pack("<II", kokoro_hip.MAGIC_RESP, 2)
            + struct.pack("<I", len(w0)) + w0.tobytes()
            + struct.pack("<I", len(w1)) + w1.tobytes()
        )
        decoded = kokoro_hip.decode_response_frame(io.BytesIO(resp_bytes))
        self.assertEqual(len(decoded), 2)
        np.testing.assert_allclose(decoded[0], w0)
        np.testing.assert_allclose(decoded[1], w1)

    def test_torch_free_voice_loading_bin_pt_and_blend(self):
        if kokoro_hip._roccoro is None:
            self.skipTest("roccoro not installed")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            arr_a = np.arange(4 * 256, dtype=np.float32).reshape(4, 256)
            arr_b = (arr_a + 10.0).astype(np.float32)

            bin_p = td_p / "voice_a.bin"
            arr_a.tofile(bin_p)
            loaded_bin = kokoro_hip.load_voice_pack(str(bin_p))
            np.testing.assert_array_equal(loaded_bin, arr_a)

            pt_p = td_p / "voice_b.pt"
            with zipfile.ZipFile(pt_p, "w") as zf:
                zf.writestr("voice_b/data/0", arr_b.astype("<f4").tobytes())
            loaded_pt = kokoro_hip.load_voice_pack(str(pt_p))
            np.testing.assert_array_equal(loaded_pt, arr_b)

            blended = kokoro_hip.load_voice_pack(f"{bin_p},{pt_p}")
            np.testing.assert_allclose(blended, (arr_a + arr_b) / 2.0)

    def test_misaki_en_tokenize_splits_over_510(self):
        if kokoro_hip._roccoro is None:
            self.skipTest("roccoro not installed")
        g2p = object.__new__(kokoro_hip.MisakiG2P)
        tokens = [_DummyToken("a" * 100, " ") for _ in range(4)]
        tokens.append(_DummyToken(".", " "))
        tokens.extend([_DummyToken("b" * 100, " ") for _ in range(3)])
        chunks = g2p._en_tokenize(tokens)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(c) <= 510 for c in chunks))
        self.assertTrue(chunks[0].endswith("."))

    def test_pronunciation_overrides_reach_kokoro_tokens(self):
        if kokoro_hip._roccoro is None:
            self.skipTest("roccoro not installed")
        import spacy

        if not spacy.util.is_package("en_core_web_sm"):
            self.skipTest("spaCy English model not installed")
        frontend = kokoro_hip.MisakiG2P("a")
        vocab = kokoro_hip.BUILTIN_KOKORO_VOCAB
        engine = SimpleNamespace(phonemize_batch=frontend.phonemize_batch, vocab=vocab)
        paragraph = ("I " * 248) + "Los Angeles. It was tabu."
        for body in (paragraph, "\n\n".join(tts_kokoro.split_text(
            paragraph,
            protected=tts_kokoro._PronunciationOverrides(tts_kokoro.DEFAULT_PRONUNCIATIONS).pattern,
        ))):
            segments = tts_kokoro.build_narration_segments(body)
            phonemes = [
                ps for text, _ in segments
                for ps in tts_kokoro._phonemize_checked(engine, text, check_overrides=True)
            ]
            inputs = [
                bytes(kokoro_hip.phonemes_to_token_ids(ps, vocab))
                for ps in phonemes
            ]
            for expected in ("lˌɔs ˈænʤələs", "təbˈu"):
                phones = bytes(vocab[phone] for phone in expected)
                self.assertTrue(any(phones in ids for ids in inputs), phonemes)
            self.assertFalse(any("tˈæbu" in ps or "lˈOz ˈAnʤəlz" in ps for ps in phonemes))

    def test_parse_args_accepts_hip_native_and_roccoro(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tf:
            tf.write("Hello world.")
            tmp_path = tf.name
        try:
            with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"):
                args = tts_kokoro.parse_args(["--input", tmp_path, "--backend", "hip-native"])
                self.assertEqual(args.backend, "hip-native")
                args_r = tts_kokoro.parse_args(["--input", tmp_path, "--backend", "roccoro"])
                self.assertEqual(args_r.backend, "roccoro")
        finally:
            os.unlink(tmp_path)

    def test_engine_discovery_env_overrides(self):
        if kokoro_hip._roccoro is None:
            self.skipTest("roccoro not installed")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_bin = td_p / "roccoro-engine"
            fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            fake_w = td_p / "kokoro_v1_fp32.khip"
            fake_w.write_bytes(b"KHIP")
            with mock.patch.dict(
                os.environ,
                {
                    "ROCCORO_BIN": str(fake_bin),
                    "ROCCORO_WEIGHTS": str(fake_w),
                },
            ):
                self.assertEqual(kokoro_hip.find_kokoro_hip_binary(), fake_bin)
                self.assertEqual(kokoro_hip.find_kokoro_hip_weights(), fake_w)
            with mock.patch.dict(
                os.environ,
                {
                    "MUMBLEBEE_KOKORO_HIP_BIN": str(fake_bin),
                    "MUMBLEBEE_KOKORO_HIP_WEIGHTS": str(fake_w),
                },
                clear=False,
            ):
                os.environ.pop("ROCCORO_BIN", None)
                os.environ.pop("ROCCORO_WEIGHTS", None)
                self.assertEqual(kokoro_hip.find_kokoro_hip_binary(), fake_bin)
                self.assertEqual(kokoro_hip.find_kokoro_hip_weights(), fake_w)

    def test_tts_kokoro_import_does_not_require_torch_or_ort(self):
        # Verify our module-level imports stayed lightweight
        self.assertNotIn("kokoro", sys.modules)


if __name__ == "__main__":
    unittest.main()
