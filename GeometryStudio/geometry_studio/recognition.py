"""Offline, local-only PaddleOCR-VL / GLM-OCR inference.

The model is a document/element recognizer, not a geometry solver. Geometry
interpretation and validation belong to the separate mathematical module.
No confidence score is fabricated from generation probabilities.
"""
from __future__ import annotations

from .question_parts import QuestionPart
from dataclasses import dataclass, field
import gc
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

from PIL import Image, ImageOps


SUPPORTED_MODELS = {
    "paddleocr_vl": "PaddleOCR-VL-1.6",
    "glm_ocr": "GLM-OCR",
}
PROMPTS = {"formula": "Formula Recognition:", "ocr": "OCR:", "text": "OCR:", "page": "OCR:"}


class RecognitionError(RuntimeError):
    """Readable failure without silently replacing the selected AI model."""


class RecognitionCancelled(RecognitionError):
    """The operation was cancelled; partial generation is not a valid result."""


@dataclass
class RecognitionResult:
    original_text: str
    model_name: str
    elapsed: float
    warnings: list[str] = field(default_factory=list)
    geometry_formula: str | None = None
    geometry_explanation: str | None = None
    question_stem: str | None = None
    requires_manual_edit: bool = False
    conversion_status: str = "not_requested"
    unresolved_math: list[str] = field(default_factory=list)
    question_parts: tuple[QuestionPart, ...] = ()
    optical_bound_conflict: bool = False
    rapidocr_original_text: str | None = None

    @property
    def cleaned_text(self) -> str:
        return clean_recognition_text(self.original_text)


def clean_recognition_text(text: str) -> str:
    """Remove a surrounding code fence and generation markers, not math.

    Do not replace signs, infer missing exponents, or rewrite inequalities.
    The unmodified decoded text remains available in RecognitionResult.
    """
    value = text.lstrip("\ufeff").strip()
    for token in ("<|im_end|>", "<|endoftext|>", "</s>", "<eos>"):
        while value.endswith(token):
            value = value[:-len(token)].rstrip()
    fenced = re.fullmatch(r"```(?:latex|tex|math|markdown|text)?[ \t]*\r?\n([\s\S]*?)\r?\n```", value, re.IGNORECASE)
    if fenced:
        value = fenced.group(1).strip()
    for token in ("<|im_end|>", "<|endoftext|>", "</s>", "<eos>"):
        while value.endswith(token):
            value = value[:-len(token)].rstrip()
    return value


def prepare_image(image: Image.Image, crop_box: tuple[int, int, int, int] | None = None,
                  max_pixels: int = 3_000_000, max_edge: int = 2600) -> Image.Image:
    """Orient, optionally crop, flatten alpha to white, and bound input size.

    Coordinates refer to the displayed, EXIF-oriented image. No thresholding,
    automatic perspective warp, or denoising is applied that could erase dots,
    minus signs, fraction bars, or thin superscripts.
    """
    if not isinstance(image, Image.Image):
        raise RecognitionError("识别输入必须是 PIL 图片；文本请直接交给数学解析模块。")
    if image.width <= 0 or image.height <= 0 or image.width * image.height > 80_000_000:
        raise RecognitionError("图片尺寸无效或超过 8000 万像素，请先裁剪或缩小。")
    if max_pixels < 1024 or max_edge < 32:
        raise RecognitionError("识别图片预算无效。")
    result = ImageOps.exif_transpose(image)
    if crop_box is not None:
        if len(crop_box) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) for v in crop_box):
            raise RecognitionError("裁剪区域必须是四个整数坐标。")
        left, top, right, bottom = crop_box
        if not (0 <= left < right <= result.width and 0 <= top < bottom <= result.height):
            raise RecognitionError("裁剪区域超出图片或区域为空。")
        result = result.crop(crop_box)
    if result.mode in ("RGBA", "LA") or "transparency" in result.info:
        rgba = result.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        result = background.convert("RGB")
    else:
        result = result.convert("RGB").copy()
    scale = min(1.0, max_edge / max(result.size), math.sqrt(max_pixels / (result.width * result.height)))
    if scale < 1:
        result = result.resize((max(1, int(result.width * scale)), max(1, int(result.height * scale))), Image.Resampling.LANCZOS)
    if result.width < 32 or result.height < 32:
        padded = Image.new("RGB", (max(32, result.width), max(32, result.height)), "white")
        padded.paste(result, ((padded.width - result.width) // 2, (padded.height - result.height) // 2))
        result = padded
    return result


def _check_cancel(cancel_event: Any) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RecognitionCancelled("识别已取消。")


class Recognizer:
    """Lazily loaded local model; each instance serializes its generations.

    ``model_dir`` must contain an actual local Transformers checkpoint, never a
    repository id. Missing model/dependency errors remain explicit. Accuracy
    tests require real weights; this class offers no fake OCR fallback.
    """

    def __init__(self, model_dir: str | Path, device: str = "auto", *,
                 max_new_tokens: int = 1024, max_image_pixels: int = 3_000_000):
        self.model_dir = Path(model_dir).expanduser().resolve()
        if device not in {"auto", "cpu", "cuda"}:
            raise RecognitionError("推理设备只支持 auto、cpu 或 cuda。")
        if not 32 <= max_new_tokens <= 8192:
            raise RecognitionError("生成长度应在 32 至 8192 个 token 之间。")
        if not 1024 <= max_image_pixels <= 20_000_000:
            raise RecognitionError("识别图像预算应在 1024 至 2000 万像素之间。")
        self.requested_device = device
        self.device = "未加载"
        self.max_new_tokens = max_new_tokens
        self.max_image_pixels = max_image_pixels
        self._processor = None
        self._model = None
        self._torch = None
        self._model_type = ""
        self._lock = threading.Lock()
        self._last_error = ""

    @property
    def model_name(self) -> str:
        if self._model_type in SUPPORTED_MODELS:
            return SUPPORTED_MODELS[self._model_type]
        try:
            self._validate_model_files()
        except RecognitionError:
            return self.model_dir.name
        return SUPPORTED_MODELS[self._model_type]

    def _validate_model_files(self) -> dict:
        if not self.model_dir.is_dir():
            raise RecognitionError(f"未找到本地识别模型目录：{self.model_dir}。请使用包含模型的完整发行版；程序不会联网下载。")
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise RecognitionError(f"本地模型缺少 config.json：{self.model_dir}。请重新获取完整发行版。")
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RecognitionError(f"本地模型配置损坏：{exc}") from exc
        if not isinstance(config, dict):
            raise RecognitionError("本地模型配置应为 JSON 对象，请使用完整发行版。")
        model_type = config.get("model_type", "")
        if model_type not in SUPPORTED_MODELS:
            raise RecognitionError(f"不支持此模型类型 {model_type!r}，本程序只加载 PaddleOCR-VL 或 GLM-OCR，不会替换成其他模型。")
        self._model_type = model_type
        weights = list(self.model_dir.glob("*.safetensors")) + list(self.model_dir.glob("pytorch_model*.bin"))
        if not weights:
            raise RecognitionError(f"{SUPPORTED_MODELS[model_type]} 缺少本地模型权重（safetensors），请使用完整发行版。")
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = self.model_dir / index_name
            if index.is_file():
                try:
                    required = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                except (OSError, ValueError, KeyError, AttributeError) as exc:
                    raise RecognitionError("模型分片索引损坏，请使用完整发行版。") from exc
                for shard in required:
                    candidate = (self.model_dir / shard).resolve()
                    if not candidate.is_relative_to(self.model_dir) or not candidate.is_file():
                        raise RecognitionError(f"缺少模型分片：{shard}。请使用完整发行版。")
        return config

    def health(self) -> dict[str, Any]:
        try:
            self._validate_model_files()
            available, error = True, self._last_error
        except RecognitionError as exc:
            available, error = False, str(exc)
        return {"available": available, "loaded": self._model is not None,
                "model_name": self.model_name, "model_dir": str(self.model_dir),
                "device": self.device, "error": error, "offline": True}

    def _load(self, cancel_event: Any = None) -> None:
        if self._model is not None:
            return
        _check_cancel(cancel_event)
        self._validate_model_files()
        # Both flags and per-call local_files_only prevent accidental network
        # access even when packaged on a machine without a Hugging Face cache.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            import torch
            import transformers
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RecognitionError(f"缺少本地识别组件：{exc}。请使用完整发行版。") from exc
        major = int(transformers.__version__.split(".")[0])
        if major < 5:
            raise RecognitionError("此模型需要 Transformers 5 或更新版本；当前推理组件过旧，请使用完整发行版。")
        if self.requested_device == "cuda" and not torch.cuda.is_available():
            raise RecognitionError("当前运行环境没有可用的 CUDA 推理后端，请选择 CPU 或自动设备。")
        self.device = "cuda" if self.requested_device != "cpu" and torch.cuda.is_available() else "cpu"
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if self.device == "cuda" else torch.float32
        _check_cancel(cancel_event)
        processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True,
                                                 trust_remote_code=False, use_fast=False)
        _check_cancel(cancel_event)
        model = AutoModelForImageTextToText.from_pretrained(
            str(self.model_dir), local_files_only=True, trust_remote_code=False,
            dtype=dtype, attn_implementation="eager")
        model = model.to(self.device).eval()
        _check_cancel(cancel_event)
        self._processor, self._model, self._torch = processor, model, torch

    def recognize(self, image: Image.Image, mode: str = "formula", cancel_event: Any = None,
                  *, crop_box: tuple[int, int, int, int] | None = None) -> RecognitionResult:
        if mode not in PROMPTS:
            raise RecognitionError("识别模式应为 formula（公式）或 ocr（文字 / 页面）。")
        _check_cancel(cancel_event)
        prepared = prepare_image(image, crop_box=crop_box, max_pixels=self.max_image_pixels)
        warnings = []
        if crop_box is None and prepared.size != ImageOps.exif_transpose(image).size:
            warnings.append("输入图像已按像素预算缩放；细小公式建议框选后重新识别。")
        if mode in {"page", "ocr", "text"}:
            warnings.append("当前为单页 / 单选区模型识别，未包含官方整页版面分析流水线；多栏或复杂页面建议分区识别并核对公式。")
        started = time.perf_counter()
        acquired = False
        try:
            while not acquired:
                _check_cancel(cancel_event)
                acquired = self._lock.acquire(timeout=0.1)
            self._load(cancel_event)
            _check_cancel(cancel_event)
            if self.device == "cpu":
                warnings.append("当前使用 CPU 本地推理；首次加载和长公式识别可能较慢。")
            prompt = "Text Recognition:" if self._model_type == "glm_ocr" and mode != "formula" else PROMPTS[mode]
            messages = [{"role": "user", "content": [
                {"type": "image", "image": prepared},
                {"type": "text", "text": prompt},
            ]}]
            inputs = self._processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt")
            # Keep image tensors at the same precision as the model. Token ids
            # and grid metadata must remain integer tensors.
            model_dtype = next(self._model.parameters()).dtype
            inputs = {key: value.to(device=self.device, dtype=model_dtype)
                      if hasattr(value, "is_floating_point") and value.is_floating_point()
                      else value.to(self.device) if hasattr(value, "to") else value
                      for key, value in inputs.items()}
            _check_cancel(cancel_event)
            from transformers import StoppingCriteria, StoppingCriteriaList

            class CancelCriteria(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return bool(cancel_event is not None and cancel_event.is_set())

            with self._torch.inference_mode():
                generated = self._model.generate(
                    **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                    use_cache=True,
                    stopping_criteria=StoppingCriteriaList([CancelCriteria()]))
            _check_cancel(cancel_event)
            new_tokens = generated[:, inputs["input_ids"].shape[1]:]
            text = self._processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
            if new_tokens.shape[1] >= self.max_new_tokens:
                warnings.append("已达到生成长度上限，结果可能被截断；请缩小选区或提高生成长度后重试。")
            if not clean_recognition_text(text):
                raise RecognitionError("本地模型未输出可用文字。请检查图片内容、改用文字模式或裁剪公式后重试。")
            _check_cancel(cancel_event)
            self._last_error = ""
            return RecognitionResult(original_text=text, model_name=self.model_name,
                                     elapsed=time.perf_counter() - started, warnings=warnings)
        except RecognitionCancelled:
            raise
        except RecognitionError as exc:
            self._last_error = str(exc)
            raise
        except Exception as exc:
            self._last_error = str(exc)
            message = str(exc)
            if "out of memory" in message.lower():
                raise RecognitionError("本地识别所需内存或显存不足。请关闭其他程序、缩小识别区域，或改用 CPU 后重试。") from exc
            raise RecognitionError(f"本地识别失败：{message}") from exc
        finally:
            if acquired:
                self._lock.release()

    def unload(self) -> None:
        """Release a model explicitly, for switching engines without duplicates."""
        with self._lock:
            self._model = None
            self._processor = None
            gc.collect()
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
            self.device = "未加载"
