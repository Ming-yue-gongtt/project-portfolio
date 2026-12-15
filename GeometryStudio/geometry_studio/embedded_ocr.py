"""GeometryStudio's embedded lightweight OCR. All inference is local."""
from __future__ import annotations

import json
import re
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

from .recognition import (
    RecognitionError, RecognitionResult, Recognizer, _check_cancel, prepare_image,
)


def _file(root, name):
    p = root / name
    if not p.is_file():
        raise RecognitionError(f"内置识图资源不完整：{name}。运行时不会联网补下载。")
    return p


def ort_session(file):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=3
    options.inter_op_num_threads=1
    return ort.InferenceSession(str(file), sess_options=options,
                                providers=["CPUExecutionProvider"])


# The embedded decoder serializes every TeX token separated by a space.
# In particular, it emits "\mathbf { z }", while the formula editor expects
# a continuous control word and group. This is a format bridge, not a repair
# of math recognized from the pixels.
_SPACED_TEX_GROUP = re.compile(
    r"(\\(?:frac|dfrac|tfrac|sqrt|text|mathrm|mathbf|mathsf|boldsymbol|operatorname|begin|end))\s+(?=\{)"
)
_TEX_SPACE = re.compile(r"\\[ \t]+|~")
_SCALAR_GREEK = re.compile(r"\\(alpha|beta|gamma|theta|lambda|rho|phi|omega)(?![A-Za-z])")
_RELATION = re.compile(r"(<=|>=|=|<|>)")
_TEX_COMMAND = re.compile(r"\\([A-Za-z]+)")
_FORMULA_TEX_COMMANDS = frozenset("""
    frac dfrac tfrac sqrt over pi alpha beta gamma theta lambda rho phi omega
    mathrm mathbf mathsf boldsymbol operatorname bf rm it
    begin end left right displaystyle textstyle quad qquad
    leq geq le ge cdot times
    sin cos tan asin acos atan sinh cosh exp log ln abs Abs Min Max
""".split())


def _formula_editor_transcription(raw):
    """Expose supported, literal scalar math as a separate editable draft.

    Keep all comparators and operands, and never infer a bounded region
    from a list of boundary equations. An unresolved TeX command,
    compound prose or a partial relation leaves only the raw text.
    """
    from .math_parser import _expression, _split, normalize_math
    from .spec import GeometryError

    # These common glyphs denote parameters in the editor; don't rewrite
    # any other unknown TeX (vectors, subscripts, overlines, integrals).
    if any(m not in _FORMULA_TEX_COMMANDS for m in _TEX_COMMAND.findall(raw)):
        return None
    source = _SPACED_TEX_GROUP.sub(r"\1", raw)
    source = _TEX_SPACE.sub(" ", source)
    source = _SCALAR_GREEK.sub(r"\1", source)
    # Older decoder output uses braces as font groups, e.g. {\bf z}.
    source = re.sub(r"\{\s*\\(?:bf|rm|it)\s+([A-Za-z0-9]+)\s*\}", r"\1", source)
    try:
        normalized = normalize_math(source)
        # A plain transcribed equation can end in a punctuation mark.
        # Trailing periods are deliberately kept: they can be decimal dots.
        statements = _split(normalized)
        if not statements or len(statements) > 32:
            return None
        for stmt in statements:
            pieces = _RELATION.split(stmt)
            if len(pieces) < 3:
                return None
            for operand in pieces[::2]:
                _expression(operand)
    except (GeometryError, TypeError, ValueError, ArithmeticError, RecursionError):
        return None
    return "; ".join(statements)


class FormulaONNX:
    """The two published Pix2Text MFR ONNX components; no PyTorch needed."""
    def __init__(self, root, decoder=None):
        from tokenizers import Tokenizer

        root=Path(root)
        self.encoder=ort_session(_file(root,"encoder_model.onnx"))
        self.decoder=ort_session(decoder or _file(root,"decoder_model.onnx"))
        self.tok=Tokenizer.from_file(str(_file(root,"tokenizer.json")))
        gen=json.loads(_file(root,"generation_config.json").read_text(encoding="utf-8"))
        self.start=int(gen["decoder_start_token_id"])
        self.eos=int(gen["eos_token_id"])
        self.pad=int(gen["pad_token_id"])
        self.shape=tuple(json.loads(_file(root,"preprocessor_config.json").read_text(encoding="utf-8"))["size"][k]
                         for k in ("width","height"))
        self.enc_input=self.encoder.get_inputs()[0].name
        self.dec_inputs={i.name for i in self.decoder.get_inputs()}
        if not {"input_ids","encoder_hidden_states"}<=self.dec_inputs or self.dec_inputs-{
            "input_ids","encoder_hidden_states","encoder_attention_mask","attention_mask"
        }:
            raise RecognitionError("内置公式模型的输入规格与程序不匹配。")

    def encode(self,image):
        pixels=np.asarray(image.convert("RGB").resize(self.shape,Image.Resampling.BICUBIC),dtype=np.float32)
        pixels=np.ascontiguousarray((pixels.transpose(2,0,1)[None]/127.5)-1.0)
        return self.encoder.run(None,{self.enc_input:pixels})[0]

    def outputs(self,hidden,ids,names=None):
        ids=np.asarray(ids,dtype=np.int64).reshape(1,-1)
        mapping={"input_ids":ids,"encoder_hidden_states":hidden}
        if "attention_mask" in self.dec_inputs:
            mapping["attention_mask"]=np.ones(ids.shape,dtype=np.int64)
        if "encoder_attention_mask" in self.dec_inputs:
            mapping["encoder_attention_mask"]=np.ones(hidden.shape[:2],dtype=np.int64)
        return self.decoder.run(names,mapping)

    def recognize(self,image,max_tokens=160,cancel_event=None):
        h=self.encode(image)
        ids=[self.start]
        for _ in range(max_tokens):
            _check_cancel(cancel_event)
            logits=self.outputs(h,ids,["logits"])[0][0,-1]
            token=int(np.argmax(logits))
            if token==self.eos:
                break
            if token==self.pad:
                raise RecognitionError("公式模型提前返回填充符，请缩小框选范围重新识别。")
            ids.append(token)
        else:
            raise RecognitionError("公式尚未完整转录；请将图片分成较小的公式区域。")
        text=self.tok.decode(ids[1:],skip_special_tokens=True).strip()
        if not text:
            raise RecognitionError("没有读出公式；请框选一个清晰的单个公式区域。")
        return text


class EmbeddedRecognizer:
    model_name="内置离线识图（公式 / 题干）"
    device="cpu"

    def __init__(self, root):
        self.model_dir=Path(root)
        self._formula=None
        self._text=None
        self._lock=threading.Lock()

    def _load_text(self):
        from rapidocr import RapidOCR
        models=self.model_dir/"text"
        return RapidOCR(params={
            "Global.log_level":"error",
            "Global.use_cls":False,
            "EngineConfig.onnxruntime.intra_op_num_threads":3,
            "EngineConfig.onnxruntime.inter_op_num_threads":1,
            "Det.model_path":str(_file(models,"PP-OCRv6_det_small.onnx")),
            "Rec.model_path":str(_file(models,"PP-OCRv6_rec_small.onnx")),
            "Cls.model_path":str(_file(models,"ch_ppocr_mobile_v2.0_cls_mobile.onnx")),
        })

    def recognize(self,image,mode="formula",crop_box=None,cancel_event=None):
        crop=prepare_image(image,crop_box)
        start=time.monotonic()
        exercise=None
        formula_draft=None
        bound_review=None
        rapidocr_original_text=None
        trace={}
        with self._lock:
            _check_cancel(cancel_event)
            try:
                if mode=="formula":
                    if self._formula is None:
                        self._formula=FormulaONNX(self.model_dir/"formula")
                    text=self._formula.recognize(crop,cancel_event=cancel_event)
                    formula_draft=_formula_editor_transcription(text)
                    warnings=["请核对公式原图，尤其是关系符、指数和积分限。本模式只转录框选公式，不补充题干条件。"]
                    model="Pix2Text MFR (ONNX)"
                elif mode in {"ocr","text","page"}:
                    from .ocr_exposure import dark_page_positive
                    crop=dark_page_positive(crop)
                    if self._text is None:self._text=self._load_text()
                    # RapidOCR receives OpenCV channel order.
                    combined=mode in {"ocr","page"}
                    out=self._text(np.ascontiguousarray(np.asarray(crop)[:,:,::-1]),
                                   use_det=True,use_cls=False,use_rec=True,
                                   return_word_box=combined,return_single_char_box=combined)
                    lines=getattr(out,"txts",None)
                    if not lines:
                        raise RecognitionError("没有读出文字；请换清晰截图或缩小框选范围。")
                    text="\n".join(lines)
                    warnings=["文字转录可能把分式、上标或积分限读成普通字符。复杂公式可单独框选。"]
                    model="PP-OCRv6 Small (ONNX)"
                    if combined:
                        from .exercise_ocr import extract_exercise,numeral_spacing_for_parsed_statement
                        def formula_crop(im):
                            _check_cancel(cancel_event)
                            if self._formula is None:
                                self._formula=FormulaONNX(self.model_dir/"formula")
                            try:
                                return self._formula.recognize(im,max_tokens=120,cancel_event=cancel_event)
                            except (SyntaxError,TypeError,ArithmeticError) as exc:
                                # An optional crop is not a reason to discard the page OCR.
                                raise ValueError(f"formula fragment not readable: {exc}") from exc
                        def plain_line(im):
                            _check_cancel(cancel_event)
                            textout=self._text(np.ascontiguousarray(np.asarray(im)[:,:,::-1]),
                                               use_det=False,use_cls=False,use_rec=True)
                            return " ".join(getattr(textout,"txts",()) or ())
                        text,exercise=extract_exercise(crop,out,formula_crop,plain_line,diagnostics=trace)
                        if (exercise and not trace.get("numeric_spacing_verified")
                                and not numeral_spacing_for_parsed_statement(crop,out,exercise.stem)):
                            trace["status"]="formula_read_incomplete"
                            trace["question_stem"]=exercise.stem
                            trace["optical_bound_conflict"]=True
                            trace["unresolved_math"]=["数字间距不能可靠确认。请对照原图核对尺寸或边界，未把它们自动拼成一个数。"]
                            exercise=None
                        if exercise:
                            from .local_bound_review import review_terminal_bound
                            bound_review=review_terminal_bound(crop,out,exercise.stem,exercise.formula,formula_crop)
                        if bound_review:
                            observed, alternative=bound_review
                            trace["status"]="conflicting_readings"
                            trace["question_stem"]=exercise.stem
                            trace["unresolved_math"]=[
                                *trace.get("unresolved_math",[]),
                                f"整行识别：{observed}；局部复读：{alternative}。请看原图确认，未更改原式。"
                            ]
                            exercise=None
                            warnings=["同一坐标限读法不一致，已保留转录并暂停生成公式。请核对原图后再转换。"]
                        elif exercise:
                            warnings=["已提取几何条件；请对照原图核对关系符、参数和边界，再校验，不会自动画图。"]
                        elif trace.get("question_parts"):
                            warnings=["已分开编号小问；公式只取各自条件，确认后再建模。"]
                        else:
                            warnings=["没有可靠地提取完整几何条件；只保留转录，未生成建模公式。可框选题干或单个公式重试。"]
                        from .integral_optical_review import verified_omega_triple_transcription
                        verified_display=verified_omega_triple_transcription(crop,out,text,formula_crop)
                        if verified_display is not None:
                            rapidocr_original_text=text
                            text=verified_display
                            warnings.append("积分符号已局部复读：整行原读 ∬n，裁片一致读出 ∭_{Ω}；未改积分范围或其他公式。")
                        model="整题分区模式（PP-OCRv6 / Pix2Text，离线）"
                else:
                    raise RecognitionError("未知的识图模式。")
            except (ImportError,OSError,RuntimeError,ValueError) as exc:
                if isinstance(exc,RecognitionError):raise
                raise RecognitionError(f"无法执行内置离线识图：{exc}") from exc
            _check_cancel(cancel_event)
            return RecognitionResult(text,model,time.monotonic()-start,warnings,
                                     exercise.formula if exercise else formula_draft,
                                     exercise.explanation if exercise else (
                                         "已把识别公式转成可编辑的数学格式，未新增题干条件。" if formula_draft else None),
                                     exercise.stem if exercise else trace.get("question_stem"),
                                     mode in {"ocr","page"} and exercise is None,
                                     "converted" if exercise or formula_draft else trace.get("status","not_requested"),
                                     trace.get("unresolved_math",[]),
                                     trace.get("question_parts",()),
                                     optical_bound_conflict=bound_review is not None or bool(trace.get("optical_bound_conflict")),
                                     rapidocr_original_text=rapidocr_original_text)


def make_recognizer(assets):
    assets=Path(assets)
    compact=assets/"geometry_ocr"
    if (compact/"source_manifest.json").is_file():
        return EmbeddedRecognizer(compact)
    return Recognizer(assets/"paddle")
