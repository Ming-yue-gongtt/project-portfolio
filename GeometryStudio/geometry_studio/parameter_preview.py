"""Conservative numeric defaults for previews. Core mathematical parsing stays strict."""
import math
import re

from .math_parser import _expression, _split, normalize_math
from .problem_parser import parse_problem
from .spec import GeometryError, MissingParameterValues

_RESERVED={'x','y','z','t','u','v','theta','rho','phi','pi','e','inf'}


def _number(expr):
    try:
        v=_expression(expr)
        if v.free_symbols or v.is_real is not True:
            return None
        n=float(v)
        return n if math.isfinite(n) and abs(n)<=100000 else None
    except (ValueError,TypeError,OverflowError,ArithmeticError):
        return None


def _ranges(text):
    result={}
    for part in _split(normalize_math(text)):
        fields=re.split(r'(<=|>=|<|>)',part)
        for i in range(1,len(fields)-1,2):
            a,op,b=fields[i-1].strip(),fields[i],fields[i+1].strip()
            if re.fullmatch(r'[A-Za-z][A-Za-z0-9]{0,30}',a) and (n:=_number(b)) is not None:
                name=a
            elif re.fullmatch(r'[A-Za-z][A-Za-z0-9]{0,30}',b) and (n:=_number(a)) is not None:
                name=b
                op={'<':'>','>':'<','<=':'>=','>=':'<='}[op]
            else:
                continue
            lo,hi=result.get(name,(-math.inf,math.inf))
            if op.startswith('>'):
                lo=max(lo,n)
            else:
                hi=min(hi,n)
            result[name]=lo,hi
    return result


def propose_preview(text, given=None, bounds=None):
    """Try the original parser first; fill only actual missing free parameters."""
    provided=dict(given or {})
    values=dict(provided)
    limits=None
    for _ in range(6):
        try:
            spec=parse_problem(text,values,bounds)
        except MissingParameterValues as exc:
            if limits is None:limits=_ranges(text)
            for name in exc.names:
                if name in values or name in _RESERVED or (len(name)!=1 and name not in limits):
                    raise
                lo,hi=limits.get(name,(-math.inf,math.inf))
                if lo>=hi:raise
                if lo<1<hi:v=1.
                elif math.isfinite(lo) and math.isfinite(hi):v=lo/2+hi/2
                elif math.isfinite(lo):v=lo+max(1.,abs(lo)*.1)
                elif math.isfinite(hi):v=hi-max(1.,abs(hi)*.1)
                else:v=1.
                if not lo<v<hi or abs(v)>100000:raise
                values[name]=v
            if len(values)-len(provided)>5:raise
        except GeometryError as exc:
            added=[n for n in values if n not in provided]
            if not added:raise
            raise MissingParameterValues(added,
                '\u65e0\u6cd5\u6821\u9a8c\u9ed8\u8ba4\u9884\u89c8\u503c\uff0c\u8bf7\u6309\u9898\u76ee\u624b\u52a8\u586b\u5199\uff1a'+'\u3001'.join(sorted(added))) from exc
        else:
            added={n:v for n,v in values.items() if n not in provided}
            if added:spec.metadata['preview_parameters']=added
            return spec
    raise GeometryError('\u6682\u65e0\u53ef\u9760\u7684\u53c2\u6570\u9884\u89c8\u503c\uff0c\u8bf7\u624b\u52a8\u8d4b\u503c\u3002')
