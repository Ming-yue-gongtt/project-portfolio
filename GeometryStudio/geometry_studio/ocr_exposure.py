"""Conservative exposure normalization for document OCR.

Only confident light/dark ink on a uniform page is eligible. This module does
not infer any text, symbols or geometry. Original high-contrast shots pass
through unchanged; callers can use recovery only when OCR's first pass fails.
"""
from PIL import Image
import numpy as np


def gray_image(image):
    img=image.convert("L")
    if max(img.size)>768:
        img.thumbnail((768,768),Image.Resampling.BOX)
    return np.asarray(img)


def paper_statistics(gray):
    lo, q25, paper, q75, hi = np.percentile(gray,(.5,25,50,75,99.5))
    # Do not relight photographs, diagrams with strong backgrounds, or noise.
    if q75-q25>8 or min(gray.shape)<18:
        return None
    return float(lo), float(paper), float(hi)


def exposure_candidate(image):
    stats=paper_statistics(gray_image(image))
    if stats is None:
        return None
    low,paper,high=stats
    up,down=high-paper,paper-low
    if down>=6 and down>=4*up and paper<=LIGHT_PAPER_MAX:
        ink=low
    elif up>=6 and up>=4*down and paper<=DARK_PAPER_MAX:
        ink=high
    else:
        return None
    # Affine tone recovery uses greyscale and no morphological change.
    # Avoid clipping shades of ink even when percentiles come from black text.
    scale=195/(paper-ink)
    table=[round(max(0,min(255,247+(i-paper)*scale))) for i in range(256)]
    return image.convert("L").point(table).convert("RGB")


# Learned using original images and deterministic tone transforms, never from
# OCR text or answers. See the calibration script in the development QA folder.
LIGHT_PAPER_MAX=232
DARK_PAPER_MAX=130


def dark_page_positive(image):
    """Normalize only unambiguous near-black paper; no light-page edits."""
    from PIL import ImageOps
    gray=gray_image(image)
    if gray.size==0 or np.median(gray)>PURE_DARK_PAPER_MAX:
        return image
    stats=paper_statistics(gray)
    if stats is None:
        return image
    low,paper,high=stats
    negative,positive=paper-low,high-paper
    if positive<PURE_DARK_MIN_INK or positive<5*negative:
        return image
    return ImageOps.invert(image.convert("RGB"))


# This profile is tighter than exposure_candidate. Approximate relighting was
# dropped after changing recognized digits on a real development crop.
PURE_DARK_PAPER_MAX=16
PURE_DARK_MIN_INK=82
