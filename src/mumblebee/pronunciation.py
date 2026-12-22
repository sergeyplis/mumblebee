"""Stage 3: Automatic Kokoro-82M pronunciation audit using misaki G2P + local LLM.

Deterministically scans cleaned book text with Kokoro's actual `misaki` phonemizer
to find OOV / foreign / multi-word / CamelCase terms, translates misaki's shorthand
IPA into standard IPA so an LLM can read it reliably, asks the local LLM to flag
only genuine mispronunciations (with a strict wall-clock timeout so it never stalls
a build), and validates every phoneme against Kokoro's exact vocabulary.
"""

from collections import Counter
from collections.abc import Container, Iterable
import concurrent.futures as cf
import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_PRONUNCIATIONS: dict[str, dict[str, str]] = {
    "Los Angeles": {"ipa": "lˌɔs ˈænʤələs"},
    "tabu": {"ipa": "təbˈu"},
}
_BUILTIN_TERMS = {term.casefold() for term in DEFAULT_PRONUNCIATIONS}
_PHONE_VOWELS = frozenset("AIOQWYaiuæɑɐɒɔəɚɛɜɪʊʌᵊᵻ")
_CHAPTER_MARKER = re.compile(r"^<<<CHAPTER:\s*(.+?)\s*>>>$")
_WORD = re.compile(r"\b[^\W\d_](?:[^\W\d_]|[-'’](?=[^\W\d_])){2,}\b")
_INTRAWORD_APOS_RE = re.compile(r"(?<=\w)[\u2018\u2019\u2032\u02bc](?=\w)")
_PLURAL_POSS_RE = re.compile(r"(?<=\w[sSzZ])\u2019(?=$|[\s,.;:!?)\]])")
_CURRENCY_SCALE_RE = re.compile(r"\$(\d+(?:\.\d+)?)\s*([KMBT])\b(?![A-Za-z0-9])")
_SCALE_WORDS = {"K": "thousand", "M": "million", "B": "billion", "T": "trillion"}
_NUM_RANGE_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*[\u2013\u2014]\s*(\d+(?:\.\d+)?%?)")
_BOOK_ABBREV_NUMS = (
    (re.compile(r"\bpp\.\s*(?=\d)"), "pages "),
    (re.compile(r"\bp\.\s*(?=\d)"), "page "),
    (re.compile(r"\bVol\.\s*(?=\d|[IVX]+\b)"), "Volume "),
    (re.compile(r"\bCh\.\s*(?=\d|[IVX]+\b)"), "Chapter "),
    (re.compile(r"\bSec\.\s*(?=\d|[IVX]+\b)"), "Section "),
)
_AMP_ACRONYMS = (
    (re.compile(r"\bAT&T\b"), "eh tee and tee"),
    (re.compile(r"\bS&P\b"), "S and P"),
)
_SCI_FORMULAS = (
    (re.compile(r"\bCO[2\u2082](?!\w)"), "C O 2"),
    (re.compile(r"\bNO[2\u2082](?!\w)"), "N O 2"),
    (re.compile(r"\bSO[2\u2082](?!\w)"), "S O 2"),
    (re.compile(r"\bH[2\u2082]O(?!\w)"), "H 2 O"),
    (re.compile(r"\bN[2\u2082]O(?!\w)"), "N 2 O"),
    (re.compile(r"\bSiO[2\u2082](?!\w)"), "S I O 2"),
    (re.compile(r"\bPM\s*2\.5(?!\d)"), "P M 2.5"),
)
_ALNUM_TERM_RE = re.compile(r"\b(?:[A-Z][A-Za-z]*[0-9\u2080-\u2089]+|[0-9]+[A-Z])[A-Za-z0-9\u2080-\u2089]*\b")


def normalize_for_misaki(text: str) -> str:
    """Normalize typographic apostrophes, hyphens, currency/ranges, and book abbreviations for Misaki G2P.

    Prevents Misaki from mangling curly-apostrophe contractions (`didn’t` -> `"did"`),
    possessives (`Darwin’s` -> `"Darwin ess"`), currency shorthand (`$10M` -> `"ten dollars M"`),
    numeric ranges (`1952–1956` -> `"nineteen hundred fifty-two..."`), and `AT&T` (`"at and T"`),
    while preserving paired `‘single quotes’`.
    """
    text = text.replace("\u2011", "-")
    text = _INTRAWORD_APOS_RE.sub("'", text)
    if "\u2019" in text:
        def _fix_plural(m: re.Match[str]) -> str:
            prefix = text[: m.start()]
            if prefix.count("\u2018") > prefix.count("\u2019"):
                return m.group(0)
            return "'"

        text = _PLURAL_POSS_RE.sub(_fix_plural, text)
    if "$" in text:
        text = _CURRENCY_SCALE_RE.sub(
            lambda m: f"{m.group(1)} {_SCALE_WORDS[m.group(2)]} dollars",
            text,
        )
    if "&" in text:
        for rx, repl in _AMP_ACRONYMS:
            text = rx.sub(repl, text)
    if "2" in text or "\u2082" in text:
        for rx, repl in _SCI_FORMULAS:
            text = rx.sub(repl, text)
    if "." in text:
        for rx, repl in _BOOK_ABBREV_NUMS:
            text = rx.sub(repl, text)
    if "\u2013" in text or "\u2014" in text:
        text = _NUM_RANGE_RE.sub(r"\1 to \2", text)
    return text

_STOP_CAPS = {
    "The", "In", "For", "This", "That", "These", "Those", "It", "Its", "We", "Our", "They",
    "Their", "He", "His", "She", "Her", "As", "But", "And", "Or", "If", "When", "While",
    "Where", "What", "Which", "Who", "Why", "How", "Here", "There", "Now", "Then", "Thus",
    "Yet", "So", "No", "Not", "All", "Some", "Many", "Most", "Much", "More", "Each", "Every",
    "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "First",
    "Second", "Third", "Such", "Both", "Even", "Only", "Also", "Still", "Since", "Because",
    "Although", "Though", "However", "Moreover", "Furthermore", "Indeed", "Perhaps", "Chapter",
    "Section", "Part", "Preface", "Introduction", "Appendix", "Acknowledgments", "Summary",
    "From", "With", "Without", "Within", "Between", "Among", "After", "Before", "During",
    "Through", "Under", "Over", "Into", "Upon", "About", "Against", "Toward", "Towards",
    "Another", "Other", "Others", "Any", "May", "Can", "Will", "Would", "Should", "Could",
    "Must", "Let", "See", "Note", "Figure", "Table", "Professor", "Dr", "Mr", "Mrs", "Ms",
}

_FOREIGN_PARTICLES = {
    "y", "de", "del", "la", "le", "da", "di", "du", "van", "von",
    "el", "al", "los", "las", "san", "santa",
}

_KNOWN_CAMEL_OK = {
    "McGraw", "MacArthur", "McDonald", "McGill", "DeVore", "LeGros",
    "ChatGPT", "AlphaFold", "ImageNet", "DeepMind", "OpenAI", "YouTube", "GitHub",
    "JavaScript", "TypeScript", "PyTorch", "TensorFlow", "PowerPoint", "LinkedIn",
}

_SKIP_REASON_RE = re.compile(
    r"\b(?:skip(?:ping)?|is fine|is correct|is acceptable|no change|already correct|remove this)\b",
    re.IGNORECASE,
)


def kokoro_ipa_to_standard(k_ipa: str) -> str:
    """Convert Kokoro/misaki shorthand IPA into standard IPA so LLMs read it accurately."""
    # Move full onset cluster before stress mark only at word start; mid-word, move at most
    # one onset consonant so compound/coda clusters (e.g. dˌipmˈInd, kˈɔɹbɪtdˈAviz) aren't split badly.
    s = re.sub(r"(?:(?<=^)|(?<=\s))([bcdfghjklmnpqrstvwxyzʧʤʃʒθðŋɹɡT]+)([ˈˌ])", r"\2\1", k_ipa)
    s = re.sub(r"([bcdfghjklmnpqrstvwxyzʧʤʃʒθðŋɹɡT])([ˈˌ])", r"\2\1", s)
    for old, new in (
        ("A", "eɪ"),
        ("I", "aɪ"),
        ("O", "oʊ"),
        ("Q", "əʊ"),
        ("W", "aʊ"),
        ("Y", "ɔɪ"),
        ("ʧ", "tʃ"),
        ("ʤ", "dʒ"),
        ("ᵊ", "ə"),
        ("ᵻ", "ɪ"),
        ("T", "t"),
    ):
        s = s.replace(old, new)
    return s


def standard_ipa_to_kokoro(ipa: str, vocab: set[str] | None = None) -> tuple[str, list[str]]:
    """Convert standard IPA into Kokoro/misaki's exact phoneme alphabet and return (norm, invalid_chars)."""
    s = ipa.strip().strip("/")
    for old, new in (
        ("tʃ", "ʧ"),
        ("dʒ", "ʤ"),
        ("eɪ", "A"),
        ("aɪ", "I"),
        ("ɑɪ", "I"),
        ("oʊ", "O"),
        ("əʊ", "Q"),
        ("aʊ", "W"),
        ("ɔɪ", "Y"),
        ("ər", "ɚ"),
        ("ɜr", "ɜɹ"),
        ("ɒ", "ɑ"),
        ("g", "ɡ"),
        ("r", "ɹ"),
        ("'", "ˈ"),
        (",", "ˌ"),
    ):
        s = s.replace(old, new)
    missing = sorted({ch for ch in s if ch not in vocab}) if vocab is not None else []
    return s, missing


def phonetic_skeleton(k_ipa: str) -> str:
    """Normalize away stress placement and minor allophonic/length notation to catch no-op edits."""
    s = re.sub(r"[ˈˌː\s]+", "", k_ipa)
    for old, new in (
        ("ɚ", "əɹ"),
        ("T", "t"),
        ("ᵊ", "ə"),
        ("ᵻ", "ɪ"),
        ("ɒ", "ɑ"),
        ("r", "ɹ"),
        ("g", "ɡ"),
    ):
        s = s.replace(old, new)
    return s


def _syllable_stresses(ipa: str) -> list[str]:
    """Associate each stress mark with its vowel in either IPA notation."""
    stresses = []
    stress = ""
    for phone in ipa:
        if phone in "ˈˌ":
            stress = phone
        elif phone in _PHONE_VOWELS:
            stresses.append(stress)
            stress = ""
    return stresses


def _is_genuinely_ambiguous(entry) -> bool:
    """Return True only for real content-word heteronyms, not 1-syllable function-word weak forms."""
    if not isinstance(entry, dict):
        return False
    vals = [v for v in set(entry.values()) if isinstance(v, str) and v]
    if len(vals) < 2:
        return False
    if len({phonetic_skeleton(v) for v in vals}) > 1:
        return True
    stresses = [tuple(_syllable_stresses(v)) for v in vals]
    return any(len(s) >= 2 for s in stresses) and len(set(stresses)) > 1


def _in_golds_with_inflection(word: str, golds: Container[str]) -> bool:
    w = word.replace("\u2019", "'")
    if w in golds or w.lower() in golds:
        return True
    wl = w.lower()
    if wl.endswith("'s") and (w[:-2] in golds or wl[:-2] in golds):
        return True
    if wl.endswith("ies") and (wl[:-3] + "y") in golds:
        return True
    if wl.endswith("es") and (wl[:-2] in golds or wl[:-1] in golds):
        return True
    if wl.endswith("s") and wl[:-1] in golds:
        return True
    if wl.endswith("ed") and (wl[:-2] in golds or wl[:-1] in golds or (wl.endswith("ied") and (wl[:-3] + "y") in golds)):
        return True
    if wl.endswith("ing") and (wl[:-3] in golds or (wl[:-3] + "e") in golds):
        return True
    if "-" in w and all((p in golds or p.lower() in golds) for p in w.split("-") if p):
        return True
    return False


def extract_candidates(text: str, pipe, max_candidates: int = 120) -> list[dict]:
    """Deterministically find OOV words, foreign/multi-word proper nouns, CamelCase, and key domain terms."""
    spoken_lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("<<<"):
            spoken_lines.append(line)
        elif match := _CHAPTER_MARKER.match(line):
            spoken_lines.extend(("", match[1] + ".", ""))
    body = "\n\n".join(" ".join(block.split()) for block in "\n".join(spoken_lines).split("\n\n"))
    body = normalize_for_misaki(body)
    lexicon = pipe.g2p.lexicon
    golds = lexicon.golds
    silvers = getattr(lexicon, "silvers", {})
    first_seen: dict[str, int] = {}

    def count_terms(matches: Iterable[re.Match[str]]) -> Counter[str]:
        counts = Counter()
        for match in matches:
            term = match[0]
            counts[term] += 1
            first_seen.setdefault(term, match.start())
        return counts

    cand_scores: dict[str, tuple[str, int]] = {}

    # 1. CamelCase / internal-cap compounds (e.g. ForAllTokens; skip Mc/Mac surnames like McCarthy)
    for w, cnt in count_terms(re.finditer(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z]*\b", body)).items():
        if w not in _KNOWN_CAMEL_OK and not re.match(r"^(?:Mc|Mac|De|La|Le|Di|Du|O')[A-Z]", w):
            cand_scores[w] = ("camel", cnt)

    # 2. Multi-word capitalized phrases with foreign particles or non-gold words
    mw_re = re.compile(
        r"\b[A-Z][a-zA-Z'’-]+(?: +(?:(?:de|del|la|le|da|di|du|van|von|y|el|al) +)?[A-Z][a-zA-Z'’-]+){1,2}\b"
    )
    for phrase, cnt in count_terms(mw_re.finditer(body)).items():
        words = phrase.split()
        if words[0] in _STOP_CAPS or words[-1] in _STOP_CAPS:
            continue
        has_foreign = any(w.lower() in _FOREIGN_PARTICLES for w in words)
        has_non_gold = any(not _in_golds_with_inflection(w, golds) for w in words if len(w) >= 2)
        if has_foreign or has_non_gold:
            cand_scores[phrase] = ("multiword", cnt)

    # 3. Silver, out-of-vocabulary, and genuine heteronym terms, including single occurrences.
    word_counts = count_terms(_WORD.finditer(body))
    casefold_counts = Counter()
    for w, cnt in word_counts.items():
        casefold_counts[w.casefold()] += cnt
        if w in cand_scores:
            continue
        word = w.replace("’", "'")
        if re.sub(r"'s$", "", word) in _KNOWN_CAMEL_OK:
            continue
        entry = golds.get(word, golds.get(word.lower()))
        if _is_genuinely_ambiguous(entry):
            cand_scores[w] = ("ambiguous", cnt)
        elif not _in_golds_with_inflection(word, golds):
            category = "silver" if word in silvers or word.lower() in silvers else "non_gold"
            cand_scores[w] = (category, cnt)

    # 3b. Repeated 2-letter ALL-CAPS OOV acronyms (e.g. VR, ML)
    for w, cnt in count_terms(re.finditer(r"\b[A-Z]{2}\b", body)).items():
        if w not in cand_scores and cnt >= 2 and w not in golds and w.lower() not in golds:
            cand_scores[w] = ("non_gold", cnt)

    # 3c. Alphanumeric formulas/acronyms invisible to _WORD (e.g. Fe2O3, B12, CH4)
    for w, cnt in count_terms(_ALNUM_TERM_RE.finditer(body)).items():
        has_subscript = any("\u2080" <= ch <= "\u2089" for ch in w)
        if w not in cand_scores and (cnt >= 2 or has_subscript) and w not in golds and w.lower() not in golds:
            cand_scores[w] = ("non_gold", cnt)

    # 4. Repeated mid-sentence proper names & technical terms, even when present in golds.
    for w, cnt in count_terms(
        re.finditer(r"(?<=[a-z,;:\s])\b([A-Z][a-z]{3,})\b(?![\u2019'][A-Za-z])", body)
    ).items():
        if w not in cand_scores and w not in _STOP_CAPS and cnt >= 4 and not _in_golds_with_inflection(w.lower(), golds):
            cand_scores[w] = ("freq_name", cnt)

    for w, cnt in word_counts.items():
        if w in cand_scores or w[0].isupper():
            continue
        if len(w) >= 8 and cnt >= 6 and w.endswith(("ous", "osis", "ism", "geny", "tomy", "logy", "morph", "pathy", "phile", "tene")):
            cand_scores[w] = ("domain_term", cnt)

    prio = {"camel": 4, "multiword": 4, "non_gold": 3, "freq_name": 2, "domain_term": 2, "silver": 2, "ambiguous": 1}

    def _rank_key(item: tuple[str, tuple[str, int]]) -> tuple[int, int, int]:
        _, (cat, cnt) = item
        eff_cnt = min(cnt, 4) if cat == "ambiguous" else cnt
        return (eff_cnt * prio[cat], prio[cat], cnt)

    ordered = sorted(
        ((term, score) for term, score in cand_scores.items() if term.casefold() not in _BUILTIN_TERMS),
        key=_rank_key,
        reverse=True,
    )

    results = []
    seen = set()
    ambiguous_kept = 0
    ambiguous_cap = max(12, max_candidates // 8)
    for term, (cat, cnt) in ordered:
        if len(results) >= max_candidates:
            break
        if cat == "ambiguous" and ambiguous_kept >= ambiguous_cap:
            continue
        folded = term.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        if cat == "ambiguous":
            ambiguous_kept += 1
        start = first_seen[term]
        end = start + len(term)
        left = max(0, start - 64)
        left = max(left, body.rfind("\n", left, start) + 1)
        right = min(end + 64, len(body))
        while left < start and left and not body[left - 1].isspace():
            left += 1
        while right > end and right < len(body) and not body[right].isspace():
            right -= 1
        snippet = body[left:right].split("\n", 1)[0].replace("\n", " ")
        ipa = _contextual_phones(pipe.g2p, snippet, start - left, term)
        if ipa is None:
            if hasattr(pipe, "phonemize_batch"):
                ipa = " ".join(pipe.phonemize_batch(term)).strip()
            else:
                ipa = " ".join(ph for _, ph, _ in pipe(term, voice="af_heart")).strip()
        results.append(
            {
                "term": term,
                "category": cat,
                "count": casefold_counts.get(folded, cnt),
                "kokoro_ipa": ipa,
                "std_ipa": kokoro_ipa_to_standard(ipa),
                "snippet": snippet,
            }
        )
    return results


def _contextual_phones(g2p, snippet: str, start: int, term: str) -> str | None:
    if not callable(g2p):
        return None
    # Misaki preserves each token's text and following whitespace. An exact span
    # match lets us distinguish a dropped word from an unaligned tokenization.
    _, tokens = g2p(snippet)
    end = start + len(term)
    pos = 0
    matched = []
    for token in tokens:
        token_end = pos + len(token.text)
        if pos >= end:
            break
        if pos >= start and token_end <= end:
            matched.append(token)
        pos = token_end + len(token.whitespace)
    spelled = "".join(token.text + token.whitespace for token in matched).rstrip()
    if spelled != term:
        return None
    return "".join((token.phonemes or "") + token.whitespace for token in matched).strip()


_BAD_GEMINATE_ONSET_RE = re.compile(r"[ˈˌ]([bcdfghjklmnpqrstvwxyzʧʤʃʒθðŋɹɡT])\1")


def filter_and_validate_fixes(
    raw_fixes: list[dict],
    cand_map: dict[str, dict],
    vocab: set[str] | None,
) -> dict[str, dict]:
    """Validate LLM-proposed fixes, rejecting invalid IPA, no-ops, and skip-comments."""
    overrides: dict[str, dict] = {}
    for item in raw_fixes:
        if not isinstance(item, dict):
            continue
        term = str(item.get("term", "")).strip()
        ftype = str(item.get("type", "ipa")).strip().lower()
        fix = str(item.get("fix", "")).strip()
        reason = str(item.get("reason", "")).strip()
        if not term or not fix or term not in cand_map or term in overrides:
            continue
        if _SKIP_REASON_RE.search(reason):
            continue
        old_ipa = cand_map[term]["kokoro_ipa"]
        if ftype == "ipa":
            norm_ipa, missing = standard_ipa_to_kokoro(fix, vocab)
            if missing or not norm_ipa:
                continue
            if any(part.count("ˈ") > 1 for part in norm_ipa.split()):
                continue
            if _BAD_GEMINATE_ONSET_RE.search(norm_ipa):
                continue
            old_stress = _syllable_stresses(old_ipa)
            if phonetic_skeleton(norm_ipa) == phonetic_skeleton(old_ipa) and (
                len(old_stress) < 2 or old_stress == _syllable_stresses(norm_ipa)
            ):
                continue
            overrides[term] = {"ipa": norm_ipa, "reason": reason}
        elif ftype == "respell":
            if fix.strip() == term:
                continue
            overrides[term] = {"respell": fix, "reason": reason}
    return overrides


def run_pronunciation_audit(
    text: str,
    book_title: str,
    api_url: str,
    model: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 120.0,
    max_candidates: int = 120,
    batch_size: int = 45,
) -> tuple[dict[str, dict], dict]:
    """Run Stage 3 pronunciation audit with strict wall-clock timeout.

    Returns (overrides_dict, stats_dict). Never raises on timeout or missing kokoro.
    """
    t0 = time.monotonic()
    deadline = t0 + max(1.0, float(timeout_s))
    stats: dict = {
        "candidates": 0,
        "fixes": 0,
        "timed_out": False,
        "skipped_reason": None,
        "elapsed_s": 0.0,
        "invalid_batches": 0,
        "needs_review": [],
    }

    pipe = None
    vocab: set[str] | None = None
    try:
        from .kokoro_hip import MisakiG2P, load_kokoro_vocab

        pipe = MisakiG2P(lang_code="a")
        vocab = set(load_kokoro_vocab())
    except Exception:
        pipe = None

    if pipe is None:
        try:
            from huggingface_hub import hf_hub_download
            from kokoro import KPipeline
        except ImportError:
            stats["skipped_reason"] = "kokoro/misaki not installed"
            stats["elapsed_s"] = round(time.monotonic() - t0, 2)
            return {}, stats

        try:
            cfg_path = hf_hub_download("hexgrad/Kokoro-82M", "config.json")
            vocab = set(json.loads(Path(cfg_path).read_text(encoding="utf-8"))["vocab"].keys())
            pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
        except Exception as exc:
            stats["skipped_reason"] = f"kokoro init failed ({exc})"
            stats["elapsed_s"] = round(time.monotonic() - t0, 2)
            return {}, stats

    candidates = extract_candidates(text, pipe, max_candidates=max_candidates)
    stats["candidates"] = len(candidates)
    if not candidates:
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        return {}, stats

    sys_prompt = """You are a meticulous American-English audiobook pronunciation editor auditing a TTS engine.
You will be given book terms with the engine's current pronunciation in IPA and an excerpt of the text.
A pronunciation marked "missing" means the engine dropped the term.

TASK:
Inspect EVERY term and its `current_ipa`. Return ONLY terms where `current_ipa` is CLEARLY WRONG, MANGLED, or AWKWARD for an educated American English audiobook listener.
Examples of REAL errors to catch:
- "Los Angeles" | current_ipa: `/ˈloʊz ˈeɪndʒəlz/` -> type "ipa", fix: `lˌɔs ˈændʒələs`
- "Ramon y Cajal" | current_ipa: `/ɹəˈmoʊn ˈwaɪ ˈkædʒəl/` -> type "ipa", fix: `ɹɑˈmoʊn i kɑˈhɑl`
- "Gehlen" | current_ipa: `/ˈdʒeɪlən/` -> type "ipa", fix: `ˈɡeɪlən`
- "tabu" | current_ipa: `/ˈtæbu/` -> type "ipa", fix: `təˈbuː`
- "ForAllTokens" | unspaced CamelCase -> type "respell", fix: `For All Tokens`

STRICT RULES:
- DO NOT include terms whose `current_ipa` is already natural and accurate in American English!
- DO NOT override standard abbreviations (`Inc`, `Ltd`, `Co`, `Corp`, `Vol`, `Ch`) or ordinary English words unless the engine genuinely mangled them (e.g., `"Inc"` -> `/ˈɪŋk/` is already standard; do NOT change it to `/ɪnˈk/`).
- Ignore minor transcription nuances (e.g., `/ɪ/` vs `/ə/`, `/ɔ/` vs `/ɑ/`, `/ɜɹ/` vs `/ɚ/`, missing length mark `ː`, or stress mark placement on 1-syllable words).
- If a term is already acceptable, OMIT IT from the JSON array completely (never include entries saying "skipping" or "acceptable").
- For CamelCase / squashed identifiers, use `"type": "respell"` with plain spaced English words.
- For pronunciation fixes, use `"type": "ipa"` with clean standard American English IPA (at most one primary stress `ˈ` per word; use `ˌ` for secondary stress).
- Return ONLY a JSON array (empty `[]` if everything in the batch sounds fine):
[{"term": "...", "type": "ipa"|"respell", "fix": "...", "reason": "short 5-10 word explanation"}]"""

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    batches = [candidates[i : i + batch_size] for i in range(0, len(candidates), batch_size)]

    def _audit_batch(batch: list[dict]) -> tuple[list[dict], str]:
        remaining = deadline - time.monotonic()
        if remaining < 5.0:
            return [], "timeout"
        lines = [
            f"- {c['term']} (x{c['count']}, {c['category']}) | "
            f"current_ipa: {('/' + c['std_ipa'] + '/') if c['std_ipa'] else 'missing'} | ctx: {c['snippet']}"
            for c in batch
        ]
        user_prompt = f"Book: {book_title}\n\nTerms to audit:\n" + "\n".join(lines)
        payload = json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 2048,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8")
        req = urllib.request.Request(api_url, data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:
                choice = json.loads(resp.read())["choices"][0]
                raw = choice["message"]["content"].strip()
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            print(f"Warning: pronunciation audit timed out / interrupted ({exc}); keeping partial results.", file=sys.stderr)
            return [], "timeout"
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            return [], "invalid"
        if choice.get("finish_reason") == "length":
            return [], "invalid"
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            try:
                items = json.loads(m.group(0))
                if isinstance(items, list):
                    return items, "ok"
            except json.JSONDecodeError:
                pass
        return [], "invalid"

    raw_fixes: list[dict] = []

    def collect(results):
        for items, status in results:
            raw_fixes.extend(items)
            stats["timed_out"] |= status == "timeout"
            stats["invalid_batches"] += status == "invalid"

    if len(batches) <= 1:
        collect(map(_audit_batch, batches))
    else:
        with cf.ThreadPoolExecutor(max_workers=min(3, len(batches))) as ex:
            collect(ex.map(_audit_batch, batches))

    cand_map = {c["term"]: c for c in candidates}
    overrides = filter_and_validate_fixes(raw_fixes, cand_map, vocab)
    for term in list(overrides):
        candidate = cand_map[term]
        if candidate["category"] == "ambiguous" and candidate["count"] > 1:
            # Applying one occurrence's reading to every occurrence can change its meaning.
            overrides.pop(term)
            stats["needs_review"].append(term)
    stats["fixes"] = len(overrides)
    stats["elapsed_s"] = round(time.monotonic() - t0, 2)
    return overrides, stats
