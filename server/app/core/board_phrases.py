"""Sign board text (as read by OCR) -> a short phrase the apps can speak.

Boards are written in English or Urdu, in capitals, with OCR noise. The apps' voice speaks
English, so every board gets an English phrase: "NO ENTRY" -> "No entry", "SCHOOL ZONE" ->
"School zone ahead, drive slow", "حد رفتار 40" -> "Speed limit 40". A board that matches no rule
is said as it is written (English place names, "Model Town, Lahore 12 km") or, for Urdu text the
voice cannot read, as "Urdu sign board".

Add a board by adding one line to EN_RULES or UR_RULES. Rules are tried top to bottom, so a more
exact rule ("NO U TURN") must come before a shorter one ("U TURN"). Patterns are matched against
the normalised text (see normalise()), as whole words.

OCR noise is cleaned in two steps before the rules are tried again:
1. fix_ocr_letters(): digits inside letter words become the letters they look like
   ("ST0P" -> "STOP", "H0SPITAL" -> "HOSPITAL"). Number words ("40", "60KM") are left alone.
2. fuzzy words: a word that is one or two look-alike letters away from a sign word is replaced by
   it ("WDRK" -> "WORK", "ENTR" -> "ENTRY"). Only letters OCR really mixes up count (O/D/Q,
   I/L/T, U/V, ...), plus one letter cut off at the start or end, so "DAY" never becomes "WAY"
   and "STEP" never becomes "STOP". English only; Urdu must match exactly.
"""
from __future__ import annotations

import functools
import re

URDU_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
# The same Urdu letter is often written (and read by OCR) with its Arabic twin.
URDU_LETTERS = str.maketrans({"ه": "ہ", "ة": "ہ", "ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ہ"})

# (regex on normalised text, phrase). {0} in the phrase = the first number group of the match.
EN_RULES: list[tuple[str, str]] = [
    (r"(?:SPEED LIMIT|MAX(?:IMUM)? SPEED|SPEED) (\d{2,3})(?: KM ?H| KPH| KMPH)?", "Speed limit {0}"),
    (r"NO ENTRY|DO NOT ENTER", "No entry"),
    (r"NO U ?TURN", "No U-turn"),
    (r"U ?TURN", "U-turn ahead"),
    (r"SCHOOL(?: ZONE| AHEAD)?", "School zone ahead, drive slow"),
    (r"HOSPITAL", "Hospital ahead"),
    (r"NO PARKING", "No parking"),
    (r"NO OVERTAKING|DO NOT OVERTAKE", "No overtaking"),
    (r"ONE WAY", "One way"),
    (r"GIVE WAY|YIELD", "Give way"),
    (r"BUS STOP", "Bus stop"),
    (r"STOP", "Stop"),
    (r"SPEED (?:BREAKER|BUMP)S?", "Speed breaker ahead"),
    (r"(?:PEDESTRIAN|ZEBRA) CROSSING", "Pedestrian crossing ahead"),
    (r"ROAD ?WORKS?|MEN AT WORK|WORK IN PROGRESS", "Road work ahead"),
    (r"(?:SHARP|DANGEROUS) (?:BEND|CURVE|TURN)", "Sharp bend ahead"),
    (r"DIVERSION", "Diversion ahead"),
    (r"KEEP LEFT", "Keep left"),
    (r"(?:DRIVE )?SLOW(?:LY)?(?: DOWN)?", "Slow down"),
]

UR_RULES: list[tuple[str, str]] = [
    (r"حد رفتار (\d{2,3})", "Speed limit {0}"),
    (r"(\d{2,3}) حد رفتار", "Speed limit {0}"),
    (r"داخلہ (?:ممنوع|بند)", "No entry"),
    (r"یو ٹرن (?:ممنوع|بند)", "No U-turn"),
    (r"یو ٹرن", "U-turn ahead"),
    (r"ا?سکول", "School zone ahead, drive slow"),
    (r"ہسپتال", "Hospital ahead"),
    (r"پارکنگ (?:ممنوع|منع)", "No parking"),
    (r"اوور ٹیکنگ (?:ممنوع|منع)", "No overtaking"),
    (r"یک طرفہ", "One way"),
    (r"رکی[ےں]|رکو", "Stop"),
    (r"ا?سپیڈ بریکر", "Speed breaker ahead"),
    (r"کام جاری ہے", "Road work ahead"),
    (r"آہستہ|آھستہ", "Slow down"),
]

# Sign words the fuzzy step may correct towards (4 letters or more: shorter words must be exact).
SIGN_WORDS = (
    "STOP SLOW SLOWLY DRIVE ENTRY ENTER SCHOOL ZONE AHEAD HOSPITAL SPEED LIMIT MAXIMUM PARKING "
    "OVERTAKING OVERTAKE TURN BREAKER BREAKERS BUMP WORK WORKS ROAD PEDESTRIAN ZEBRA CROSSING "
    "DIVERSION KEEP LEFT YIELD GIVE PROGRESS SHARP DANGEROUS BEND CURVE"
).split()
# Letters OCR confuses with each other (both directions).
LOOK_ALIKE = {frozenset(p) for p in (
    "OD", "OQ", "DQ", "OC", "CG", "IL", "IJ", "IT", "LT", "UV", "VY", "MN", "MW", "NH",
    "RP", "RK", "PF", "EF", "BE", "BR", "BD",
)}
# Short sign words (4 letters, e.g. STOP, SLOW, WORK) are easy to hit by accident ("TOP", "STOR"),
# so for them only one swap of the most common look-alikes counts, and no cut-off letter.
STRONG_ALIKE = {frozenset(p) for p in ("OD", "OQ", "DQ", "IL", "UV")}

_EN = [(re.compile(rf"(?<![A-Z0-9])(?:{p})(?![A-Z0-9])"), phrase) for p, phrase in EN_RULES]
_UR = [(re.compile(rf"(?<!\w)(?:{p})(?!\w)"), phrase) for p, phrase in UR_RULES]


def normalise(text: str) -> str:
    """Upper case, Urdu digits -> 0-9, one Urdu spelling per letter, punctuation -> spaces."""
    t = text.translate(URDU_DIGITS).translate(URDU_LETTERS).upper()
    t = re.sub(r"(?<=[A-Z])\||\|(?=[A-Z])", "I", t)  # "|" next to a letter is an I
    t = t.replace("-", " ")
    t = re.sub(r"[^\w\s]", " ", t)  # "·", ":", "/", "!" ...
    return re.sub(r"\s+", " ", t).strip()


_DIGIT_AS_LETTER = str.maketrans("015", "OIS")


def fix_ocr_letters(norm: str) -> str:
    """In words that start with a letter and have at least 3 letters, 0/1/5 -> O/I/S."""
    def fix(m: re.Match) -> str:
        """Turn digits that OCR put inside a letter word back into letters ("ST0P" -> "STOP")."""
        w = m.group(0)
        if w[0].isalpha() and sum(c.isalpha() for c in w) >= 3 and any(c.isdigit() for c in w):
            return w.translate(_DIGIT_AS_LETTER)
        return w

    return re.sub(r"[A-Z0-9]+", fix, norm)


def _word_cost(word: str, target: str) -> int | None:
    """Look-alike edits from an OCR word to a sign word, or None if it is not a near reading."""
    short = len(target) <= 4
    alike = STRONG_ALIKE if short else LOOK_ALIKE
    ends = ((0, target),) if short else ((0, target), (1, target[1:]), (1, target[:-1]))  # cut-off letter
    best = None
    for cut, t in ends:
        if len(word) != len(t):
            continue
        cost = cut
        for a, b in zip(word, t):
            if a != b:
                if frozenset((a, b)) not in alike:
                    break
                cost += 1
        else:
            best = cost if best is None else min(best, cost)
    return best


def fuzzy_words(norm: str, max_edits: int = 2) -> str:
    """Replace words that are near readings of a sign word (see the module notes)."""
    if max_edits <= 0:
        return norm
    out = []
    for w in norm.split(" "):
        if w.isalpha() and w.isascii() and w not in SIGN_WORDS and len(w) >= 3:
            best = None
            for target in SIGN_WORDS:
                limit = min(max_edits, 1 if len(target) <= 6 else 2)
                c = _word_cost(w, target)
                if c is not None and 0 < c <= limit and (best is None or c < best[0]):
                    best = (c, target)
            if best is not None:
                w = best[1]
        out.append(w)
    return " ".join(out)


def _plain(text: str) -> str:
    """How an unmatched English board is said: lines joined with commas, capitals made readable."""
    parts = [p.strip() for p in text.split("·") if p.strip()]
    out = []
    for p in parts:
        words = []
        for w in p.split():
            if re.fullmatch(r"KMS?", w, re.I):
                words.append("km")
            elif w.isupper() and len(w) > 1 and w.isalpha():
                words.append(w.capitalize())
            else:
                words.append(w)
        out.append(" ".join(words))
    return ", ".join(out)


@functools.lru_cache(maxsize=256)
def table_phrase(text: str, lang: str = "en", fuzzy_max: int = 2) -> str | None:
    """The phrase from the tables, or None if no rule matches (even after cleaning OCR noise)."""
    norm = normalise(text)
    rules = (_UR + _EN) if lang == "ur" else (_EN + _UR)
    tries = [norm]
    cleaned = fix_ocr_letters(norm)
    tries.append(cleaned)
    tries.append(fuzzy_words(cleaned, fuzzy_max))
    for t in dict.fromkeys(tries):  # exact text first, then the cleaned versions
        for rx, phrase in rules:
            m = rx.search(t)
            if m:
                return phrase.format(*m.groups())
    return None


def _is_urdu(word: str) -> bool:
    """Does this word use Urdu letters (the voice cannot read them)?"""
    return any("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f" for ch in word)


def english_part(text: str) -> str:
    """The English lines of a board (Urdu words left out; a line inside another one dropped):
    "9th ایونیو · 9th Avenue · زیرو پوائنٹ" -> "9th Avenue". Empty if there is no English."""
    parts = []
    for line in text.split("·"):
        words = [w for w in line.split() if not _is_urdu(w)]
        part = " ".join(words).strip()
        if sum(ch.isalnum() for ch in part) >= 3 and any(ch.isalpha() for ch in part):  # "I-10, I-11" counts
            parts.append(part)
    low = [p.lower() for p in parts]
    keep = [p for i, p in enumerate(parts) if not any(i != j and low[i] in low[j] for j in range(len(parts)))]
    return " · ".join(dict.fromkeys(keep))


def spoken_phrase(text: str, lang: str = "en", fuzzy_max: int = 2) -> str:
    """The phrase to speak for a board. Rules for both languages are tried (boards often mix them).
    No rule: an Urdu board with English lines says those (2026-12-13), only Urdu: "Urdu sign board"."""
    phrase = table_phrase(text, lang, fuzzy_max)
    if phrase is not None:
        return phrase
    if lang == "ur":
        english = english_part(text)
        return _plain(english) if english else "Urdu sign board"
    return _plain(text)
