"""Independent pixel reread for a suspicious final digit of an explicit bound.

A disagreement suspends the draft. It never drops, replaces or adds a digit.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .recognition import RecognitionCancelled


_EDGE_CHAIN = re.compile(
    r"(?:^|(?<=[,，;；:：、]))(?P<chain>(?P<lower>[+\-−]?[0-9]{1,5})(?:<=|≤|<)"
    r"[xyz](?:<=|≤|<)(?P<upper>[+\-−]?[0-9]{2,5}))"
    r"(?=$|[，,；;。.)）]|所围|围成|构成)"
)
_CANON_CHAIN = re.compile(r"([+\-]?[0-9]{1,5})(<=|<)([xyz])(<=|<)([+\-]?[0-9]{1,5})")
_STYLE = re.compile(r"\\(?:mathbf|mathit|mathrm|boldsymbol|mathsf|textstyle|displaystyle)\b")
_CMP_WORD = re.compile(r"\\(?:leq|le)(?![A-Za-z])")


def _canonical_chain(source):
    return source.replace("−", "-").replace("≤", "<=")


def _local_reading(source):
    """Parse a complete, literal read of one chain, not embedded prose."""
    source = _CMP_WORD.sub("<=", source)
    source = _STYLE.sub("", source)
    source = re.sub(r"[\s{}]", "", source)
    candidate = _canonical_chain(source)
    return candidate if _CANON_CHAIN.fullmatch(candidate) else None


def _glyph_extent(item):
    try:
        p = np.asarray(item[2], dtype=float)
        confidence = float(item[1])
        if p.shape != (4, 2) or not np.isfinite(p).all() or not math.isfinite(confidence):
            return None
    except (ValueError, IndexError, TypeError, OverflowError):
        return None
    left, top = p.min(axis=0)
    right, bottom = p.max(axis=0)
    if right <= left or bottom <= top or not 0 <= confidence <= 1:
        return None
    return left, top, right, bottom, confidence


def review_terminal_bound(image, output, stem, draft, recognize_formula):
    """Return a pair of disagreeing observations, or no action.

    Require one literal chain already present in both the selected stem and
    the geometry draft. Only a narrow, low-confidence trailing CTC digit can
    trigger three small crops of the entire observed clause. If any optical
    read fails, differs in the prefix, or keeps the disputed digit, do nothing.
    """
    if not stem or not draft:
        return None
    compact_stem = _canonical_chain("".join(stem.split()))
    draft_clauses = set(map(_canonical_chain, re.split(r"[,;，；\n]", "".join(draft.split()))))
    for items in getattr(output, "word_results", None) or ():
        if items is None:
            continue
        glyphs = [v for v in items if isinstance(v, (list, tuple)) and len(v) > 2
                  and isinstance(v[0], str) and v[0].strip()]
        if not 6 <= len(glyphs) <= 250 or any(len(v[0].strip()) != 1 for v in glyphs):
            continue
        raw = "".join(v[0].strip() for v in glyphs)
        # Never investigate solution/citation/formula from a header or caption.
        if re.search(r"出处|答案|提示|解答", raw):
            continue
        for m in _EDGE_CHAIN.finditer(raw):
            # A dot followed by a digit is part of a decimal, not a delimiter.
            if re.match(r"\.[0-9]", raw[m.end("chain"):]):
                continue
            observed = _canonical_chain(m["chain"])
            if observed not in draft_clauses:
                continue
            # Require the literal same chain at a terminal boundary in the
            # selected stem, not a substring of another numeric bound.
            scope = re.compile(r"(?:^|(?<=[,，;；:：、]))" + re.escape(observed)
                               + r"(?=$|[，,；;。.)）]|所围|围成|构成)")
            if not scope.search(compact_stem):
                continue
            box = [_glyph_extent(item) for item in glyphs[m.start("chain"):m.end("chain")]]
            if any(p is None for p in box):
                continue
            prior, tail = box[-2], box[-1]
            ordinary_width = prior[2] - prior[0]
            if not (prior[4] >= .95 and tail[4] <= .83
                    and tail[2]-tail[0] <= .65 * ordinary_width
                    and -.15 * ordinary_width <= tail[0]-prior[2] <= .35 * ordinary_width):
                continue
            # An isolated lexical prefix/sign change is not this failure mode.
            alternative = observed[:-1]
            if not _CANON_CHAIN.fullmatch(alternative):
                continue
            left, top = min(p[0] for p in box), min(p[1] for p in box)
            right, bottom = max(p[2] for p in box), max(p[3] for p in box)
            h = bottom - top
            if (h < 12 or right-left < 24 or left < 0 or top < 0
                    or right > image.width or bottom > image.height):
                continue
            # Keep the full CTC bounding rectangle, including its extra digit.
            # Only context whitespace differs. Every reading must agree.
            crops = set()
            for dx,dy in ((.09,.10),(.06,.10),(.12,.14)):
                px,py = round(dx*h),round(dy*h)
                crops.add((max(0, math.floor(left)-px), max(0, math.floor(top)-py),
                           min(image.width, math.ceil(right)+px), min(image.height, math.ceil(bottom)+py)))
            if len(crops) < 3:
                continue
            for crop in sorted(crops):
                try:
                    number = _local_reading(recognize_formula(image.crop(crop)))
                except RecognitionCancelled:
                    raise
                except (TypeError, ValueError, RuntimeError, ArithmeticError, SyntaxError):
                    break
                if number != alternative:
                    break
            else:
                return observed, alternative
    return None
