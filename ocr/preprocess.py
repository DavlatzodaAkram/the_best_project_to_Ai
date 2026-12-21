"""Загрузка и предобработка изображений для OCR."""
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_HEIGHT = 1000  # минимальная высота изображения для стабильного OCR
MAX_SIDE = 6000    # максимальный размер большей стороны в пикселях (защита памяти)


def load_image(path) -> Image.Image | None:
    """Открывает изображение и возвращает PIL.Image в RGB или None при ошибке."""
    path = Path(path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        logger.warning(f"Неподдерживаемое расширение: {path.suffix}")
        return None
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except Exception as e:
        logger.error(f"Не удалось открыть изображение {path}: {e}")
        return None


def _deskew(binary: np.ndarray) -> np.ndarray:
    """Выравнивает наклон текста. Вход: бинарное изображение (текст чёрный на белом)."""
    inverted = cv2.bitwise_not(binary)
    coords = np.column_stack(np.where(inverted > 0))
    if len(coords) < 100:
        return binary
    angle = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))[-1]
    if angle > 45:
        angle -= 90
    if abs(angle) < 0.5 or abs(angle) > 15:
        return binary  # малый угол не трогаем, большой скорее всего ошибка оценки
    h, w = binary.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        binary,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_image(img: Image.Image) -> np.ndarray | None:
    """Возвращает бинарное изображение (numpy, uint8) готовое для OCR или None при ошибке."""
    try:
        gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)

        h, w = gray.shape[:2]
        if h == 0 or w == 0:
            return None

        max_dim = max(h, w)
        if max_dim > MAX_SIDE:
            # Уменьшаем слишком большие изображения до MAX_SIDE по большей стороне
            scale = MAX_SIDE / max_dim
            gray = cv2.resize(
                gray,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        elif h < MIN_HEIGHT:
            # Увеличиваем мелкие изображения, но не превышая MAX_SIDE по большей стороне
            scale = min(MIN_HEIGHT / h, MAX_SIDE / max_dim)
            if scale > 1.0:
                gray = cv2.resize(
                    gray,
                    (max(1, int(w * scale)), max(1, int(h * scale))),
                    interpolation=cv2.INTER_CUBIC,
                )

        # Выравнивание контраста
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # Бинаризация с адаптивным порогом
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
        )

        return _deskew(binary)
    except Exception as e:
        logger.error(f"Ошибка предобработки: {e}", exc_info=True)
        return None
