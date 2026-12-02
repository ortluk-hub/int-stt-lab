"""Frozen character vocabulary and text normalisation.

``VOCAB`` and ``VOCAB_VERSION`` are part of the checkpoint contract: the final
layer has one logit per symbol, so editing either invalidates every trained
output head.  ``test_text.py`` freezes the exact symbol order to catch that.

Digits
------
Training targets are spoken form ("one two three main street"), so the model
never strictly needs digit symbols.  They stay in the vocabulary on purpose:
the written-form ablation (targets containing "123") can then be run later
without resizing the head and throwing away the pretrain stage.  The cost is
ten logits that train toward zero.

Number-to-speech
----------------
Spoken addresses use "oh" for a zero ("one oh five").  The targets here use
"zero", so whatever produces transcripts must map "oh" to "zero", or the
recording script must say "zero".  That mapping is deliberately *not* done
here: silently rewriting a listener-relevant word would hide a data bug.
"""

from __future__ import annotations

import hashlib
import unicodedata
from dataclasses import dataclass

BLANK = 0
LETTERS = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
EXTRA = (" ", "'", "-")

CHARS = "".join(EXTRA) + LETTERS + DIGITS
VOCAB = ("<blank>",) + tuple(CHARS)
VOCAB_SIZE = len(VOCAB)
VOCAB_VERSION = "1"

STOI = {symbol: index for index, symbol in enumerate(VOCAB)}
ITOS = dict(enumerate(VOCAB))

_ALLOWED = frozenset(LETTERS + DIGITS + "'-")

_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)

SPOKEN_DIGITS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

# Address and media-control abbreviations.  Deliberately small: a full text
# normalisation grammar is its own project, and the fine-tune corpus should
# arrive already written in the form the model is expected to emit.
ABBREV = {
    "st": "street",
    "str": "street",
    "ave": "avenue",
    "av": "avenue",
    "rd": "road",
    "blvd": "boulevard",
    "ln": "lane",
    "dr": "drive",
    "ct": "court",
    "pl": "place",
    "sq": "square",
    "ter": "terrace",
    "cir": "circle",
    "hwy": "highway",
    "pkwy": "parkway",
    "expy": "expressway",
    "apt": "apartment",
    "ste": "suite",
    "mt": "mount",
    "n": "north",
    "s": "south",
    "e": "east",
    "w": "west",
}


@dataclass(frozen=True)
class Normalised:
    text: str
    dropped: tuple[str, ...] = ()


def _spoken(piece: str) -> list[str]:
    """Expand one whitespace-free token into spoken-form words.

    Digit runs are spoken individually, which is what addresses need
    ("123" -> "one two three").  Apostrophes and hyphens never split a word, so
    "o'brien" and "well-known" survive intact.
    """
    if not piece:
        return []
    if piece in ABBREV:
        return ABBREV[piece].split()

    words: list[str] = []
    buffer = ""
    mode: str | None = None
    for char in piece:
        if char in DIGITS:
            kind = "digit"
        elif char in LETTERS:
            kind = "letter"
        else:  # apostrophe or hyphen: part of the current word
            buffer += char
            continue
        if mode is not None and kind != mode:
            if mode == "digit":
                words.extend(SPOKEN_DIGITS[digits] for digits in buffer)
            else:
                words.append(buffer)
            buffer = ""
        buffer += char
        mode = kind
    if buffer:
        if mode == "digit":
            words.extend(SPOKEN_DIGITS[digits] for digits in buffer)
        else:
            words.append(buffer)
    return words


def normalise(text: str, targets: str = "spoken") -> Normalised:
    """Normalise raw text into model targets.

    ``targets="spoken"`` expands digits and abbreviations; ``"written"`` keeps
    digits so the ITN-less ablation can be measured against the same head.
    Characters outside the frozen vocabulary are dropped and reported rather
    than mapped to something arbitrary.
    """
    if targets not in ("spoken", "written"):
        raise ValueError(f"targets must be 'spoken' or 'written', got {targets!r}")

    folded = unicodedata.normalize("NFKC", text).lower().translate(_TRANSLATE)

    words: list[str] = []
    dropped: list[str] = []
    for raw in folded.split():
        cleaned: list[str] = []
        for char in raw:
            if char in _ALLOWED:
                cleaned.append(char)
            else:
                dropped.append(char)
                cleaned.append(" ")
        for piece in "".join(cleaned).split():
            if targets == "spoken":
                words.extend(_spoken(piece))
            else:
                piece = piece.strip("'-")
                if piece:
                    words.append(piece)

    return Normalised(" ".join(words), tuple(sorted(set(dropped))))


def encode(text: str, targets: str = "spoken", already_normalised: bool = False) -> list[int]:
    """Encode text to CTC target ids.  A KeyError here is a bug, not user input."""
    normalised = Normalised(text) if already_normalised else normalise(text, targets)
    return [STOI[char] for char in normalised.text]


def decode(ids, collapse: bool = True, blank: int = BLANK) -> str:
    """Decode ids back to text, undoing CTC repeats and blanks by default.

    With ``collapse=True`` this is greedy CTC decoding, which cannot emit two
    identical adjacent characters: "evergreen" needs e, blank, e.  A trained
    model learns to emit that blank; ``decode`` of an ``encode``d target does
    not, so round-trip identity only holds with ``collapse=False``.
    """
    out: list[str] = []
    previous: int | None = None
    for raw in ids:
        index = int(raw)
        if index == blank:
            previous = None
            continue
        if collapse and index == previous:
            continue
        out.append(ITOS[index])
        previous = index
    return "".join(out)


def vocab_fingerprint() -> str:
    """Stable hash of the frozen vocabulary, for checkpoint metadata."""
    return hashlib.sha256("\x1f".join(VOCAB).encode()).hexdigest()
