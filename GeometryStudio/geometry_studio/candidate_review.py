"""Explicit review actions for non-unique or incomplete geometry.

A suggestion is not a recognized answer. Only already-vetted geometry notes
may be presented as one selectable item, never as automatic conversion.
"""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class GeometryReview:
    title: str
    formula: str
    purpose: str

_PURPOSE={
    'ambiguous_geometry':'题面未选定边界、轨迹或方向。此项只是候选，不代表原题答案。',
    'unbounded_geometry':'只预览用户指定的有限截取；截取值不来自原题。',
    'source_formula_conflict':'仅预览原印公式的指定部分，不修正原题，也不代表原题有确定结论。',
    'insufficient_geometry':'题面缺少函数。先在公式中用你的实际函数替换占位，再补参数。',
}
_FORMULA_START=re.compile(r'(?:[A-Za-z0-9(.+-][A-Za-z0-9 ^*./()+\-]*?|[xyz])\s*(?:<=|>=|=|<|>)')

def build_reviews(status, notes):
    if status not in _PURPOSE:
        return ()
    result=[]
    for line in notes:
        if not isinstance(line,str) or not len(line)<=2000 or '\n' in line:
            continue
        name,mark,core=line.strip().partition('：')
        if mark:
            if not re.fullmatch(r'[\u3400-\u9fff +\-0-9A-Za-z()]{2,50}',name):
                continue
            title,formula=name,core.strip()
        else:
            title,formula=f'候选 {len(result)+1}',line.strip()
        if ';' not in formula or not _FORMULA_START.match(formula):
            continue
        # Formula preview notes can have one Chinese orientation clause. Other
        # prose fragments must not be reinterpreted as an editor-ready formula.
        stripped=re.sub(r'(?:^|;)\s*法向[:：](?:[xyz][+-]|内|外)(?=\s*(?:;|$))','',formula)
        if not re.fullmatch(r'[A-Za-z0-9;=<> ^*./()+\-,:]+',stripped):
            continue
        if status=='insufficient_geometry' and not re.search(r'\b[fgh]\([xy]\)',formula):
            continue
        if status=='unbounded_geometry':
            if not re.match(r'[xyz]min\s*<=\s*[xyz]\s*<=\s*[xyz]max\s*;',formula):
                continue
            title='有限截取（填写上下限）'
        if status=='source_formula_conflict' and '预览' not in title:
            if not re.match(r'x\s*=.+;\s*y\s*=.+;\s*z\s*=.+;\s*[0-9.-]+\s*<=\s*t\s*<=',formula):
                continue
            title='仅预览题面印出的坐标式' 
        if any(p.formula==formula for p in result):
            continue
        result.append(GeometryReview(title,formula,_PURPOSE[status]))
    return tuple(result)
