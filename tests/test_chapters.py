import numpy as np
import unittest

from mumblebee.tts_kokoro import (
    SAMPLE_RATE,
    _intra_paragraph_pause,
    apply_pronunciations,
    build_atempo_chain,
    build_narration_segments,
    parse_chaptered_book,
    slugify_chapter,
    split_long_paragraph,
    strip_duplicate_chapter_heading,
    trim_chunk_silence,
)


class TestChapterAndAudioUtils(unittest.TestCase):
    def test_parse_chaptered_book(self):
        sample = (
            "<<<BOOK_TITLE: Growing Young>>>\n"
            "<<<BOOK_AUTHOR: Ashley Montagu>>>\n\n"
            "<<<CHAPTER: Preface>>>\n\n"
            "First paragraph.\n\n"
            "<<<CHAPTER: Chapter 1: Neoteny>>>\n\n"
            "Body of chapter one.\n"
        )
        meta, chapters = parse_chaptered_book(sample)
        self.assertEqual(meta, {"title": "Growing Young", "author": "Ashley Montagu"})
        self.assertEqual(len(chapters), 2)
        self.assertEqual(chapters[0], ("Preface", "First paragraph."))
        self.assertEqual(chapters[1], ("Chapter 1: Neoteny", "Body of chapter one."))

    def test_slugify_chapter(self):
        self.assertEqual(slugify_chapter("Chapter 1: Neoteny & Evolution?"), "Chapter_1_Neoteny_Evolution")
        self.assertLessEqual(len(slugify_chapter("A" * 100, max_len=32)), 32)

    def test_atempo_chain(self):
        self.assertIsNone(build_atempo_chain(1.0))
        self.assertEqual(build_atempo_chain(1.3), "atempo=1.3")
        self.assertEqual(build_atempo_chain(2.5), "atempo=2.0,atempo=1.25")

    def test_strip_duplicate_chapter_heading(self):
        self.assertEqual(
            strip_duplicate_chapter_heading("Preface", "Preface\nSometimes one has to say difficult things."),
            "Sometimes one has to say difficult things.",
        )
        self.assertEqual(
            strip_duplicate_chapter_heading(
                "Chapter 1: Neoteny and Evolution",
                "Neoteny and Evolution\n\nIt is the possibility of escaping.",
            ),
            "It is the possibility of escaping.",
        )
        self.assertEqual(
            strip_duplicate_chapter_heading(
                "Communication from a Flying Saucer",
                "Communication\nfrom a\nFlying Saucer\n\nThe paperback edition.",
            ),
            "The paperback edition.",
        )

    def test_build_narration_segments_pauses(self):
        body = "A Short Subheading\n\nFirst full paragraph of prose.\n\nSecond full paragraph of prose."
        segs = build_narration_segments(
            body,
            chapter_title="Preface",
            chapter_pause=1.2,
            heading_pause=0.7,
            paragraph_pause=0.45,
        )
        self.assertEqual(segs[0], ("Preface.", 1.2))
        self.assertEqual(segs[1], ("A Short Subheading.", 0.7))
        self.assertEqual(segs[2], ("First full paragraph of prose.", 0.45))
        self.assertEqual(segs[3], ("Second full paragraph of prose.", 0.0))

    def test_los_angeles_pronunciation_override(self):
        out = apply_pronunciations("University of California at Los Angeles.", {"Los Angeles": "lˌɔs ˈænʤələs"})
        self.assertEqual(out, "University of California at [Los Angeles](/lˌɔs ˈænʤələs/).")
        # Idempotent if already overridden
        self.assertEqual(apply_pronunciations(out, {"Los Angeles": "lˌɔs ˈænʤələs"}), out)

    def test_split_long_paragraph_respects_quotes_abbrevs_and_clauses(self):
        # Closing quote after period must break sentences cleanly (not merge into word-chopped blob)
        quoted = (
            "Dr. Smith wrote, \u201c" + ("clear prose " * 25).strip() + ".\u201d "
            + ("Then the next sentence continued smoothly " * 7).strip() + "."
        )
        chunks = split_long_paragraph(quoted, max_chars=400)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].endswith(".\u201d"))
        self.assertTrue(chunks[1].startswith("Then the next sentence"))

        # Single long sentence must split at a comma/clause boundary, never mid-noun-phrase
        clause_sent = (
            "In the earliest days of the disk drive industry, "
            + ("engineers carefully evaluated the capacity of each new magnetic platter, " * 3).strip()
            + " and they eventually delivered a dramatically smaller product."
        )
        c_chunks = split_long_paragraph(clause_sent, max_chars=220)
        self.assertGreater(len(c_chunks), 1)
        for ch in c_chunks[:-1]:
            self.assertTrue(ch.endswith((",", ";", ":", "\u2014", "\u2013", ".")), repr(ch[-40:]))

    def test_build_narration_segments_full_paragraph_mode(self):
        long_para = ("This is a long sentence inside a single paragraph. " * 15).strip()
        segs = build_narration_segments(long_para, max_chunk_chars=None)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0][0], long_para)

    def test_trim_chunk_silence_and_intra_paragraph_pause(self):
        lead = np.zeros(int(0.32 * SAMPLE_RATE), dtype=np.float32)
        speech = 0.2 * np.sin(np.linspace(0, 200 * np.pi, int(0.50 * SAMPLE_RATE), dtype=np.float32))
        trail = np.zeros(int(0.52 * SAMPLE_RATE), dtype=np.float32)
        raw = np.concatenate([lead, speech, trail])
        trimmed = trim_chunk_silence(raw, SAMPLE_RATE, rms_threshold=0.002, pad_ms=40.0)
        # Should preserve ~0.50s speech + ~0.08s guard margin (removing ~0.76s dead silence)
        self.assertGreater(trimmed.size, int(0.52 * SAMPLE_RATE))
        self.assertLess(trimmed.size, int(0.65 * SAMPLE_RATE))
        # All-silent chunk trims cleanly to empty
        self.assertEqual(trim_chunk_silence(np.zeros(SAMPLE_RATE, dtype=np.float32)).size, 0)
        # Intra-paragraph pause scaling
        self.assertEqual(_intra_paragraph_pause("həlˈO."), 0.28)
        self.assertEqual(_intra_paragraph_pause("həlˈO.\u201d"), 0.28)
        self.assertEqual(_intra_paragraph_pause("həlˈO,"), 0.10)
        self.assertEqual(_intra_paragraph_pause("həlˈO"), 0.0)


if __name__ == "__main__":
    unittest.main()
