'''Scope a visual reread to one suspected compact integral and its subscript.'''
from __future__ import annotations

import math
import re
import numpy as np

from .recognition import RecognitionCancelled


_CTC = re.compile(r"计算[Ii]=(?P<reading>∬n)(?=[√(A-Za-z])")
_COMPLETE_LOCAL = re.compile(r"(?:\\iiint|∭)_\{?(?:\\Omega|Ω)\}?")
_VISUAL = "∭_{Ω}"


def _quad(item):
    try:
        p = np.asarray(item[2], dtype=float)
        if p.shape != (4, 2) or not np.isfinite(p).all():
            return None
        return p
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _three_close_strokes(image, box):
    '''Count consistent closely spaced vertical ink tracks above the subscript.

    This catches three compact integral strokes, not three symbols separated
    across a line. Optical model agreement is still required.
    '''
    l, t, r, b = box
    h = b - t
    ymin, ymax = round(t + .27*h), round(t + .49*h)
    xmin, xmax = round(l + .04*h), round(r)
    if ymax-ymin < 4 or xmax-xmin < 9:
        return False
    pixels = np.asarray(image.crop((xmin,ymin,xmax,ymax)).convert("L"))
    centers = []
    for line in pixels:
        dark = np.flatnonzero(line < 170)
        runs = np.split(dark,np.flatnonzero(np.diff(dark)>1)+1)
        if len(runs)!=3 or any(not len(a) or len(a)>.26*h for a in runs):
            continue
        m=np.array([np.median(a) for a in runs])
        sep=np.diff(m)
        if min(sep)<max(2,.12*h) or max(sep)>.40*h or max(sep)>1.65*min(sep):
            continue
        centers.append(m)
    return len(centers)>=math.ceil(.74*pixels.shape[0]) and bool(
        np.max(np.ptp(np.array(centers),axis=0)) <= max(2,.13*h))


def verified_omega_triple_transcription(image, output, text, read_formula):
    '''Return corrected line display only with three unanimous exact visual reads.

    Do not infer an integral order from an integrand, variable count,
    differential symbol, or geometry classification. It is not a parser.
    '''
    locations=[]
    for line, items in zip(getattr(output,"txts",None) or (),getattr(output,"word_results",None) or ()):
        if not isinstance(line,str) or items is None:
            continue
        visible=[(i,c) for i,c in enumerate(line) if not c.isspace()]
        raw="".join(c for _,c in visible)
        matches=list(_CTC.finditer(raw))
        if not matches:
            continue
        for m in matches:
            locations.append((line,visible,raw,items,m))
    if len(locations)!=1:
        return None
    line,visible,raw,items,m=locations[0]
    glyphs=[g for g in items if isinstance(g,(list,tuple)) and len(g)>2 and
            isinstance(g[0],str) and g[0].strip()]
    if "".join(g[0].strip() for g in glyphs)!=raw or any(len(g[0].strip())!=1 for g in glyphs):
        return None
    ia,ib=m.span("reading")
    both=[_quad(g) for g in glyphs[ia:ib]]
    if any(p is None for p in both):
        return None
    allp=np.concatenate(both)
    l,t=allp.min(axis=0); r,b=allp.max(axis=0)
    h=b-t
    if h<19 or not .95*h<=r-l<=1.8*h or not (0<=l<r<=image.width and 0<=t<b<=image.height):
        return None
    if not _three_close_strokes(image,(l,t,r,b)):
        return None
    crops=set()
    for left,up in ((.04,.12),(.08,.12),(.04,.08)):
        crops.add((max(0,round(l+left*h)),max(0,round(t-up*h)),
                  min(image.width,round(r+.08*h)),min(image.height,round(b+.08*h))))
    if len(crops)!=3:
        return None
    for crop in sorted(crops):
        try:
            read="".join(read_formula(image.crop(crop)).split())
        except RecognitionCancelled:
            raise
        except (ValueError,RuntimeError,TypeError,ArithmeticError,OSError,AttributeError,SyntaxError):
            return None
        if not _COMPLETE_LOCAL.fullmatch(read) or read.count("{")!=read.count("}"):
            return None
    if text.count(line)!=1:
        return None
    start,stop=visible[ia][0],visible[ib-1][0]+1
    return text.replace(line,line[:start]+_VISUAL+line[stop:],1)
