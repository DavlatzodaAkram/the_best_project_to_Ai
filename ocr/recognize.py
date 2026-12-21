"""Распознавание текста: базовый Tesseract и дообученная модель."""
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytesseract
from PIL import Image

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FINETUNED_LANG = "tgk_ft"  # имя файла models/tgk_ft.traineddata
TESS_CONFIG = "--oem 3 --psm 6"


class OCRRecognitionError(RuntimeError):
    """Ошибка при выполнении распознавания текста в Tesseract."""


def _to_pil(image) -> Image.Image:
    """Приводит numpy-массив или PIL-изображение к PIL.Image."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    return image


def _available_langs() -> set:
    try:
        return set(pytesseract.get_languages(config=""))
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError):
        return set()


def _pick_baseline_lang() -> str:
    langs = _available_langs()
    if "tgk" in langs:
        return "tgk"
    if "rus" in langs:
        logger.warning("Языковой пакет tgk не найден, используется rus.")
        return "rus"
    return "tgk"


def _extract_text_and_confidence(data: Dict[str, List]) -> Tuple[str, float]:
    """Собирает текст с сохранением строк/абзацев и считает среднюю уверенность из image_to_data."""
    confs: List[float] = []
    blocks: Dict[Tuple[int, int, int], Dict[int, List[str]]] = {}

    n_items = len(data.get("text", []))
    for i in range(n_items):
        word = str(data["text"][i]).strip()
        if not word:
            continue
        try:
            conf_val = float(data["conf"][i])
        except (ValueError, TypeError):
            conf_val = -1.0

        if conf_val >= 0:
            confs.append(conf_val)

        block_key = (
            int(data["page_num"][i]),
            int(data["block_num"][i]),
            int(data["par_num"][i]),
        )
        line_num = int(data["line_num"][i])
        blocks.setdefault(block_key, {}).setdefault(line_num, []).append(word)

    paragraphs: List[str] = []
    for lines_dict in blocks.values():
        lines = [" ".join(words) for words in lines_dict.values() if words]
        if lines:
            paragraphs.append("\n".join(lines))

    text = "\n\n".join(paragraphs).strip()
    confidence = round(sum(confs) / len(confs), 2) if confs else 0.0
    return text, confidence


def _run_tesseract(pil: Image.Image, lang: str, extra: str = "") -> Tuple[str, float]:
    """Запускает Tesseract один раз (image_to_data) и возвращает текст и среднюю уверенность в %."""
    config = f"{TESS_CONFIG} {extra}".strip()
    data = pytesseract.image_to_data(
        pil, lang=lang, config=config, output_type=pytesseract.Output.DICT
    )
    return _extract_text_and_confidence(data)


def recognize_baseline(image) -> Tuple[str, float]:
    """Распознавание базовым Tesseract. Возвращает (текст, уверенность в %)."""
    try:
        return _run_tesseract(_to_pil(image), _pick_baseline_lang())
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as e:
        logger.error(f"Ошибка Tesseract: {e}")
        raise OCRRecognitionError(f"Ошибка базового Tesseract: {e}") from e


def recognize_finetuned(image) -> Tuple[str, float]:
    """
    Распознавание дообученной моделью из models/tgk_ft.traineddata.
    Если файла нет, использует базовый Tesseract с предупреждением в лог.
    """
    model_file = MODELS_DIR / f"{FINETUNED_LANG}.traineddata"
    if not model_file.exists():
        logger.warning(f"Модель {model_file} не найдена, используется базовый Tesseract.")
        return recognize_baseline(image)
    try:
        extra = f'--tessdata-dir "{MODELS_DIR}"'
        return _run_tesseract(_to_pil(image), FINETUNED_LANG, extra)
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError) as e:
        logger.error(f"Ошибка дообученной модели: {e}")
        raise OCRRecognitionError(f"Ошибка дообученной модели: {e}") from e
