"""Vocabulary and normalisation tests.  Pure Python, no torch needed.

Run either with pytest or directly: ``python src/tests/test_text.py``.
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from stt import text


def test_vocab_is_frozen() -> None:
    """The exact symbol order is a checkpoint contract; fail loudly if edited."""
    assert text.VOCAB_SIZE == 40, text.VOCAB_SIZE
    assert text.VOCAB[0] == "<blank>"
    assert "".join(text.VOCAB[1:]) == " '-" + "abcdefghijklmnopqrstuvwxyz" + "0123456789"
    assert len(text.VOCAB) == len(set(text.VOCAB)), "duplicate symbol in vocabulary"
    assert len(text.vocab_fingerprint()) == 64


def test_digits_are_spoken() -> None:
    assert text.normalise("Call 555 1234").text == "call five five five one two three four"


def test_written_mode_keeps_digits() -> None:
    """The ITN ablation must remain possible without resizing the head."""
    assert text.normalise("123 Main St", targets="written").text == "123 main st"


def test_address_abbreviations() -> None:
    assert text.normalise("742 Evergreen Ter").text == "seven four two evergreen terrace"


def test_punctuation_is_dropped_and_reported() -> None:
    result = text.normalise("Hello, world!")
    assert result.text == "hello world"
    assert set(result.dropped) == {",", "!"}


def test_apostrophes_and_hyphens_survive() -> None:
    assert text.normalise("o'brien well-known").text == "o'brien well-known"


def test_curly_apostrophe_is_folded() -> None:
    assert text.normalise("it\u2019s here").text == "it's here"


def test_unknown_characters_are_dropped() -> None:
    result = text.normalise("caf\u00e9")
    assert result.text == "caf"
    assert "\u00e9" in result.dropped


def test_encode_decode_roundtrip() -> None:
    """Targets survive decoding when CTC collapse is off."""
    for phrase in ("play the next track", "volume up", "one oh five", "742 evergreen terrace"):
        encoded = text.encode(phrase)
        assert text.decode(encoded, collapse=False) == text.normalise(phrase).text, phrase


def test_greedy_collapse_cannot_produce_doubled_letters() -> None:
    """Documented CTC discriminator: doubled letters need an interleaved blank.

    This is not a bug -- a trained model emits e, blank, e for "ee".  It is
    pinned here so nobody "fixes" the collapse rule, and because street names
    like Evergreen, Willow and Cooper are where it shows up.
    """
    assert text.decode(text.encode("evergreen")) == "evergren"
    assert text.decode(text.encode("evergreen"), collapse=False) == "evergreen"


def test_ctc_collapse() -> None:
    blank = text.BLANK
    a, b = text.STOI["a"], text.STOI["b"]
    assert text.decode([a, a, blank, a, b]) == "aab"
    assert text.decode([a, a, blank, a, b], collapse=False) == "aaab"


def test_invalid_targets_mode() -> None:
    try:
        text.normalise("x", targets="grapheme")
    except ValueError:
        return
    raise AssertionError("normalise accepted an unknown targets mode")


def main() -> int:
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
            except Exception as error:  # noqa: BLE001 - test runner
                failures += 1
                print(f"FAIL {name}: {type(error).__name__}: {error}")
            else:
                print(f"ok   {name}")
    print(f"\n{'FAILED' if failures else 'PASSED'}: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
