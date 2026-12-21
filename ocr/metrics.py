"""Расчёт CER и оценка качества на тестовом наборе."""
import logging
from pathlib import Path

from ocr.preprocess import SUPPORTED_EXTENSIONS, load_image, preprocess_image
from ocr.recognize import OCRRecognitionError, recognize_baseline, recognize_finetuned

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    """Убирает лишние пробелы и переносы строк."""
    return " ".join(text.split())


def levenshtein(a: str, b: str) -> int:
    """Расстояние Левенштейна между двумя строками."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Процент ошибок по символам (CER) в процентах."""
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 100.0
    return levenshtein(ref, hyp) / len(ref) * 100


def evaluate(folder) -> tuple[float, float]:
    """
    Прогоняет пары «изображение + .txt с эталонным текстом» из папки.
    Возвращает средний CER базового и дообученного распознавания (в %).
    """
    folder = Path(folder)
    if not folder.is_dir():
        logger.error(f"Папка для оценки не найдена: {folder}")
        return 0.0, 0.0

    base_scores, ft_scores = [], []

    for image_path in sorted(folder.iterdir()):
        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        ref_path = image_path.with_suffix(".txt")
        if not ref_path.exists():
            logger.warning(f"Нет эталонного текста для {image_path.name}")
            continue

        pil = load_image(image_path)
        if pil is None:
            continue
        processed = preprocess_image(pil)
        if processed is None:
            continue

        reference = ref_path.read_text(encoding="utf-8")
        try:
            hyp_base, _ = recognize_baseline(processed)
            hyp_ft, _ = recognize_finetuned(processed)
        except OCRRecognitionError as e:
            logger.error(f"Ошибка распознавания файла {image_path.name}: {e}")
            continue

        base_scores.append(cer(reference, hyp_base))
        ft_scores.append(cer(reference, hyp_ft))

    if not base_scores:
        logger.warning(f"В папке {folder} нет валидных пар изображение + .txt.")
        return 0.0, 0.0

    return sum(base_scores) / len(base_scores), sum(ft_scores) / len(ft_scores)
