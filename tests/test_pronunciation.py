import io
import json
import types
import unittest
from unittest import mock

from mumblebee.pronunciation import (
    _is_genuinely_ambiguous,
    extract_candidates,
    filter_and_validate_fixes,
    kokoro_ipa_to_standard,
    normalize_for_misaki,
    phonetic_skeleton,
    run_pronunciation_audit,
    standard_ipa_to_kokoro,
)
from mumblebee.kokoro_hip import BUILTIN_KOKORO_VOCAB
from mumblebee.tts_kokoro import _phonemize_checked, apply_pronunciations, build_narration_segments


class TestPronunciationAudit(unittest.TestCase):
    def test_ipa_roundtrip_and_vocab_validation(self):
        self.assertEqual(kokoro_ipa_to_standard("lˈOz ˈAnʤəlz"), "ˈloʊz ˈeɪndʒəlz")
        self.assertEqual(kokoro_ipa_to_standard("tˈʊɹɪŋ"), "ˈtʊɹɪŋ")

        vocab = set("lˌɔs ˈænʤələsɡɑɹOAIWYʧɚəɪiːu")
        norm, missing = standard_ipa_to_kokoro("lˌɔs ˈændʒələs", vocab)
        self.assertEqual(norm, "lˌɔs ˈænʤələs")
        self.assertEqual(missing, [])

        # British ɒ and ASCII g/r normalize cleanly into American Kokoro symbols
        norm2, missing2 = standard_ipa_to_kokoro("ˈgeɪlɒr", vocab)
        self.assertEqual(norm2, "ˈɡAlɑɹ")
        self.assertEqual(missing2, [])

        # Invalid character caught
        _, bad_missing = standard_ipa_to_kokoro("ˈɡAl@n", vocab)
        self.assertEqual(bad_missing, ["@"])

    def test_filter_rejects_noops_skips_and_invalid_chars(self):
        vocab = set("lˌɔs ˈænʤələsɡAlnəbɛɹtuː")
        cand_map = {
            "Gehlen": {"kokoro_ipa": "ʤˈAlən"},
            "Baer": {"kokoro_ipa": "bˈɛɹ"},
            "tabu": {"kokoro_ipa": "tˈæbu"},
            "ForAllTokens": {"kokoro_ipa": "fˌɔɹˈɔltˈOkᵊnz"},
        }
        raw = [
            {"term": "Gehlen", "type": "ipa", "fix": "ˈgeɪlən", "reason": "German hard G"},
            {"term": "Baer", "type": "ipa", "fix": "ˈbɛɹ", "reason": "Stress placement only"},
            {"term": "tabu", "type": "ipa", "fix": "təˈbuː", "reason": "Actually current is fine. Skipping."},
            {"term": "ForAllTokens", "type": "respell", "fix": "For All Tokens", "reason": "CamelCase"},
            {"term": "Gehlen", "type": "ipa", "fix": "ˈɡAlən", "reason": "Duplicate"},
        ]
        out = filter_and_validate_fixes(raw, cand_map, vocab)
        self.assertEqual(set(out.keys()), {"Gehlen", "ForAllTokens"})
        self.assertEqual(out["Gehlen"]["ipa"], "ˈɡAlən")
        self.assertEqual(out["ForAllTokens"]["respell"], "For All Tokens")
        self.assertEqual(phonetic_skeleton("bˈɛɹ"), phonetic_skeleton("ˈbɛɹ"))

    def test_filter_keeps_a_change_in_stressed_syllable(self):
        candidate = {"record": {"kokoro_ipa": "ɹˈɛkɔɹd"}}
        fixes = [{"term": "record", "fix": "ɹɛˈkɔɹd"}]
        out = filter_and_validate_fixes(fixes, candidate, set(BUILTIN_KOKORO_VOCAB))
        self.assertEqual(out["record"]["ipa"], "ɹɛˈkɔɹd")

    def test_apply_pronunciations_supports_ipa_and_respell(self):
        table = {
            "Los Angeles": {"ipa": "lˌɔs ˈænʤələs"},
            "ForAllTokens": {"respell": "For All Tokens"},
        }
        res = apply_pronunciations("In Los Angeles we run ForAllTokens.", table)
        self.assertEqual(res, "In [Los Angeles](/lˌɔs ˈænʤələs/) we run For All Tokens.")
        # Idempotent
        self.assertEqual(apply_pronunciations(res, table), res)

    def test_longer_phrase_is_protected_from_overlapping_replacements(self):
        table = {"York": {"respell": "fork"}, "New York City": "nˌu jˌɔɹk sˈɪTi"}
        result = apply_pronunciations("New York City and York.", table)
        self.assertEqual(result, "[New York City](/nˌu jˌɔɹk sˈɪTi/) and fork.")
        self.assertEqual(apply_pronunciations(result, table), result)

    def test_builtin_overrides_survive_chunk_boundary_and_work_in_headings(self):
        segments = build_narration_segments(("I " * 248) + "Los Angeles today.", chapter_title="Tabu")
        self.assertEqual(segments[0], ("[Tabu](/təbˈu/).", 1.2))
        self.assertEqual(segments[-1][0], "[Los Angeles](/lˌɔs ˈænʤələs/) today.")

    def test_preflight_rejects_dropped_or_unsupported_override(self):
        engine = types.SimpleNamespace(
            phonemize_batch=mock.Mock(return_value=["tˈæbu"]),
            vocab=BUILTIN_KOKORO_VOCAB,
        )
        with self.assertRaisesRegex(RuntimeError, "did not preserve"):
            _phonemize_checked(engine, "[tabu](/təbˈu/).", check_overrides=True)
        engine.phonemize_batch.return_value = ["təbˈu"]
        self.assertEqual(_phonemize_checked(engine, "[tabu](/təbˈu/).", check_overrides=True), ["təbˈu"])
        with self.assertRaisesRegex(RuntimeError, "did not preserve"):
            _phonemize_checked(engine, "[tabu](/təbˈu/) and [tabu](/təbˈu/).", check_overrides=True)
        with self.assertRaisesRegex(RuntimeError, "unsupported phones"):
            _phonemize_checked(engine, "[tabu](/t@bu/).", check_overrides=True)
        engine.phonemize_batch.return_value = ["lˌɔs", "ˈænʤələs"]
        with self.assertRaisesRegex(RuntimeError, "did not preserve"):
            _phonemize_checked(engine, "[Los Angeles](/lˌɔs ˈænʤələs/).", check_overrides=True)

    def test_audit_considers_single_occurrences_and_spoken_headings(self):
        class G2P:
            lexicon = types.SimpleNamespace(golds={"one": "", "met": "", "we": ""})

            def __call__(self, text):
                words = text.removesuffix(".").split()
                tokens = [
                    types.SimpleNamespace(
                        text=word, whitespace=" ", phonemes="vɔɹp" if word == "vorp" else None,
                    )
                    for word in words
                ]
                return "", tokens

        pipe = types.SimpleNamespace(g2p=G2P())
        text = "<<<BOOK_AUTHOR: Unsung Author>>>\n<<<CHAPTER: Zénaga>>>\n\nWe met one vorp.\n"
        terms = {c["term"]: c for c in extract_candidates(text, pipe)}
        self.assertEqual(terms["vorp"]["kokoro_ipa"], "vɔɹp")
        self.assertEqual(terms["vorp"]["snippet"], "We met one vorp.")
        self.assertEqual(terms["Zénaga"]["kokoro_ipa"], "")
        self.assertNotIn("Unsung Author", terms)

    def test_audit_timeout_gracefully_returns_partial(self):
        fake_cands = [
            {"term": "Gehlen", "category": "freq_name", "count": 6, "kokoro_ipa": "ʤˈAlən", "std_ipa": "ˈdʒeɪlən", "snippet": "Gehlen wrote..."}
        ]
        with mock.patch("mumblebee.kokoro_hip.MisakiG2P"), \
             mock.patch("mumblebee.kokoro_hip.load_kokoro_vocab", return_value=BUILTIN_KOKORO_VOCAB), \
             mock.patch("mumblebee.pronunciation.extract_candidates", return_value=fake_cands), \
             mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            overrides, stats = run_pronunciation_audit(
                "Gehlen wrote...", "Demo", "http://127.0.0.1:8080/v1/chat/completions", "mock",
                timeout_s=10.0,
            )
        self.assertEqual(overrides, {})
        self.assertTrue(stats["timed_out"])

    def test_audit_distinguishes_incomplete_response_and_ambiguous_fix(self):
        candidate = {
            "term": "record", "category": "ambiguous", "count": 2,
            "kokoro_ipa": "ɹˈɛkɔɹd", "std_ipa": "ˈɹɛkɔɹd", "snippet": "They will record the record.",
        }
        reply = json.dumps([{"term": "record", "fix": "ɹɛˈkɔɹd"}])
        for content, finish_reason, invalid, needs_review in (
            (reply, "stop", 0, ["record"]),
            (reply, "length", 1, []),
            ("[", "stop", 1, []),
        ):
            body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
            with self.subTest(finish_reason=finish_reason, content=content), \
                 mock.patch("mumblebee.kokoro_hip.MisakiG2P"), \
                 mock.patch("mumblebee.kokoro_hip.load_kokoro_vocab", return_value=BUILTIN_KOKORO_VOCAB), \
                 mock.patch("mumblebee.pronunciation.extract_candidates", return_value=[candidate]), \
                 mock.patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(body).encode())):
                overrides, stats = run_pronunciation_audit(
                    candidate["snippet"], "Demo", "http://127.0.0.1:8080/v1/chat/completions", "mock",
                )
            self.assertEqual(overrides, {})
            self.assertEqual(stats["invalid_batches"], invalid)
            self.assertEqual(stats["needs_review"], needs_review)

    def test_extract_candidates_keeps_curly_apostrophe_contractions_intact(self):
        fake_pipe = types.SimpleNamespace(
            g2p=types.SimpleNamespace(
                lexicon=types.SimpleNamespace(
                    golds={"didn't": 1, "doesn't": 1, "isn't": 1, "wasn't": 1, "company": 1, "market": 1, "work": 1}
                )
            )
        )
        class _Pipe:
            g2p = fake_pipe.g2p
            def __call__(self, text, **kwargs):
                return [(None, "tɛst", None)]

        body = (
            "The company\u2019s product didn\u2019t fit and doesn\u2019t work. "
            "It isn\u2019t clear why it wasn\u2019t obvious to Bucyrus and Bucyrus."
        )
        cands = extract_candidates(body, _Pipe(), max_candidates=20)
        terms = {c["term"] for c in cands}
        for broken in ("didn", "doesn", "isn", "wasn", "didn\u2019t", "doesn\u2019t", "isn\u2019t", "wasn\u2019t", "company\u2019s"):
            self.assertNotIn(broken, terms)
        self.assertIn("Bucyrus", terms)

    def test_normalize_for_misaki_and_curly_override_matching(self):
        self.assertEqual(
            normalize_for_misaki("Darwin\u2019s work didn\u2019t fail customers\u2019 read\u2011write tests."),
            "Darwin's work didn't fail customers' read-write tests.",
        )
        self.assertEqual(normalize_for_misaki("\u2018dogs\u2019"), "\u2018dogs\u2019")
        self.assertEqual(
            normalize_for_misaki("AT&T raised $10M and $2.5B in 1952\u20131956 (pp. 12\u201315, Vol. 2, Ch. 3, 5\u201310%)."),
            "eh tee and tee raised 10 million dollars and 2.5 billion dollars in 1952 to 1956 (pages 12 to 15, Volume 2, Chapter 3, 5 to 10%).",
        )
        self.assertEqual(normalize_for_misaki("read-write and 14-inch"), "read-write and 14-inch")
        segments = build_narration_segments(
            "Darwin\u2019s finches didn\u2019t vanish.",
            chapter_title="Darwin\u2019s Chapter",
            pronunciations={"Darwin\u2019s": {"ipa": "dˈɑɹwɪnz"}},
        )
        self.assertEqual(segments[0][0], "[Darwin's](/dˈɑɹwɪnz/) Chapter.")
        self.assertEqual(segments[1][0], "[Darwin's](/dˈɑɹwɪnz/) finches didn't vanish.")

    def test_ambiguous_filter_skips_function_words_and_keeps_freq_names(self):
        self.assertFalse(_is_genuinely_ambiguous({"DEFAULT": "ðæt", "DT": "ðˈæt"}))
        self.assertFalse(_is_genuinely_ambiguous({"DEFAULT": "hæv", "None": "hˈæv"}))
        self.assertTrue(_is_genuinely_ambiguous({"DEFAULT": "ɹˈɛkəɹd", "VERB": "ɹəkˈɔɹd"}))
        self.assertTrue(_is_genuinely_ambiguous({"DEFAULT": "lˈIv", "VERB": "lˈɪv"}))

        class _Pipe:
            g2p = types.SimpleNamespace(
                lexicon=types.SimpleNamespace(
                    golds={
                        "that": {"DEFAULT": "ðæt", "DT": "ðˈæt"},
                        "have": {"DEFAULT": "hæv", "None": "hˈæv"},
                        "record": {"DEFAULT": "ɹˈɛkəɹd", "VERB": "ɹəkˈɔɹd"},
                        "Gehlen": "ʤˈAlən",
                        "said": "sˈɛd",
                    }
                )
            )
            def __call__(self, text, **kwargs):
                return [(None, "tɛst", None)]

        body = (
            ("that have " * 50)
            + "said Gehlen. said Gehlen. said Gehlen. said Gehlen. "
            + "We record the record in VR and VR."
        )
        cands = extract_candidates(body, _Pipe(), max_candidates=20)
        by_term = {c["term"]: c["category"] for c in cands}
        self.assertNotIn("that", by_term)
        self.assertNotIn("have", by_term)
        self.assertEqual(by_term.get("Gehlen"), "freq_name")
        self.assertEqual(by_term.get("record"), "ambiguous")
        self.assertEqual(by_term.get("VR"), "non_gold")

    def test_stress_relocation_known_camel_and_malformed_llm_ipa(self):
        # Word-initial onset cluster moves as a unit; mid-word moves at most one onset consonant.
        self.assertEqual(kokoro_ipa_to_standard("dˌipmˈInd"), "ˌdipˈmaɪnd")
        self.assertEqual(kokoro_ipa_to_standard("kˈɔɹbɪtdˈAviz"), "ˈkɔɹbɪtˈdeɪviz")
        self.assertEqual(kokoro_ipa_to_standard("sˈupəɹtˌʌkskˈɑɹt"), "ˈsupəɹˌtʌksˈkɑɹt")
        self.assertEqual(kokoro_ipa_to_standard("stɹˈɪks"), "ˈstɹɪks")

        vocab = set(BUILTIN_KOKORO_VOCAB)
        cand_map = {
            "DeepMind": {"kokoro_ipa": "dˌipmˈInd"},
            "Kalai": {"kokoro_ipa": "kˈælI"},
            "Orseau": {"kokoro_ipa": "ˈɔɹsO"},
            "Dayan": {"kokoro_ipa": "dˈAən"},
        }
        raw = [
            {"term": "DeepMind", "type": "ipa", "fix": "ˌdiˈpmɑɪnd", "reason": "Bogus ɑɪ no-op"},
            {"term": "Kalai", "type": "ipa", "fix": "ˈkɑˈlI", "reason": "Double primary stress"},
            {"term": "Orseau", "type": "ipa", "fix": "ɔˈssO", "reason": "Geminate onset"},
            {"term": "Dayan", "type": "ipa", "fix": "ˈdAjən", "reason": "Missing palatal glide"},
        ]
        out = filter_and_validate_fixes(raw, cand_map, vocab)
        self.assertEqual(list(out.keys()), ["Dayan"])

        class _Pipe:
            g2p = types.SimpleNamespace(lexicon=types.SimpleNamespace(golds={"is": "ɪz"}))

            def __call__(self, text, **kwargs):
                return [(None, "tɛst", None)]

        cands = extract_candidates("DeepMind is here. DeepMind\u2019s team is here.", _Pipe(), max_candidates=20)
        terms = {c["term"] for c in cands}
        self.assertNotIn("DeepMind", terms)
        self.assertNotIn("DeepMind\u2019s", terms)

    def test_scientific_formulas_normalized_and_alnum_candidates_extracted(self):
        self.assertEqual(
            normalize_for_misaki("CO2, CO\u2082's, NO2, SO2, H2O, H\u2082O, N2O, SiO2, and PM2.5."),
            "C O 2, C O 2's, N O 2, S O 2, H 2 O, H 2 O, N 2 O, S I O 2, and P M 2.5.",
        )

        class _Pipe:
            g2p = types.SimpleNamespace(lexicon=types.SimpleNamespace(golds={"and": "ænd"}))

            def __call__(self, text, **kwargs):
                return [(None, "tɛst", None)]

        cands = extract_candidates("CO2 emissions and Fe2O3 and Fe2O3 and CH\u2084.", _Pipe(), max_candidates=20)
        terms = {c["term"] for c in cands}
        self.assertNotIn("CO2", terms)
        self.assertIn("Fe2O3", terms)
        self.assertIn("CH\u2084", terms)


if __name__ == "__main__":
    unittest.main()
