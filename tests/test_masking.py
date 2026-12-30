"""Display masking of digit runs (crelt.detect.mask_numbers / mask_text)."""
import pytest

from crelt.detect import mask_numbers, mask_text

CASES = [
    ("713 ) 853 - 3512", "713 ) *** - ****"),
    ("+44 20 7783 6000", "+44 2* **** ****"),
    ("00713-5618833", "007**-*******"),
]
UNCHANGED = [
    "1997-2001",
    "Wed, 14 Nov 2000 06:01:07 -0500",
    "713-***-**** x****",
]


@pytest.mark.parametrize("raw,masked", CASES)
def test_grouped_digits_masked(raw, masked):
    assert mask_numbers(raw) == masked
    assert mask_text(raw) == masked


@pytest.mark.parametrize("text", UNCHANGED)
def test_left_unchanged(text):
    assert mask_numbers(text) == text
    assert mask_text(text) == text
