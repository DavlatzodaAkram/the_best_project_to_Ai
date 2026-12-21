"""Генерация обучающих строк на таджикском для дообучения Tesseract."""
import logging
import math
from pathlib import Path
import random
import sys
from typing import List

from PIL import Image, ImageDraw, ImageFilter, ImageFont

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
logger = logging.getLogger("make_train_data")

BASE_DIR = Path(__file__).resolve().parent
CORPUS = BASE_DIR / "data" / "corpus_tgk.txt"
OUT_DIR = BASE_DIR / "data" / "train"

# Группы шрифтов-кандидатов для разных ОС/дистрибутивов (берётся первый найденный в группе)
FONT_CANDIDATE_GROUPS: List[List[str]] = [
    [
        "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/Library/Fonts/NotoSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    [
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ],
    [
        "/usr/share/fonts/liberation-serif/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
        "C:/Windows/Fonts/times.ttf",
    ],
    [
        "/usr/share/fonts/pt-sans-fonts/PTS56F.ttf",
        "/usr/share/fonts/truetype/paratype/PTS55F.ttf",
        "C:/Windows/Fonts/calibri.ttf",
    ],
]

SIZES = [28, 32, 36, 40]
SAMPLES_PER_LINE = 3
MAX_ROTATE_DEG = 1.5
SEED = 42


def find_fonts() -> List[str]:
    """Ищет доступные шрифты из групп кандидатов (берёт первый найденный в каждой группе)."""
    found: List[str] = []
    for group in FONT_CANDIDATE_GROUPS:
        for candidate in group:
            if Path(candidate).is_file():
                found.append(candidate)
                break
    return found


def render(text: str, font_path: str, size: int) -> Image.Image:
    """Рисует строку текста на белом фоне с запасом по высоте для поворота без обрезки."""
    font = ImageFont.truetype(font_path, size)
    left, top, right, bottom = font.getbbox(text)
    text_w = max(right - left, 1)
    text_h = max(bottom - top, 1)

    pad_x = 20
    rot_shift = int(math.ceil((text_w + 2 * pad_x) * math.sin(math.radians(MAX_ROTATE_DEG))))
    pad_y = max(12, rot_shift + 10)

    width = max(text_w + 2 * pad_x, 200)
    height = text_h + 2 * pad_y

    img = Image.new("L", (width, height), 255)
    draw_x = pad_x - left
    draw_y = pad_y - top
    ImageDraw.Draw(img).text((draw_x, draw_y), text, font=font, fill=random.randint(0, 40))

    angle = random.uniform(-MAX_ROTATE_DEG, MAX_ROTATE_DEG)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255, expand=False)
    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.8)))
    return img


def main() -> None:
    fonts = find_fonts()
    if not fonts:
        logger.error(
            "Не найден ни один подходящий шрифт с поддержкой кириллицы/таджикского алфавита. "
            "Установите пакеты шрифтов (например, Noto Sans, DejaVu Sans или Liberation Serif)."
        )
        sys.exit(1)

    if not CORPUS.is_file():
        logger.error("Файл корпуса не найден: %s", CORPUS)
        sys.exit(1)

    logger.info("Найдено шрифтов: %d (%s)", len(fonts), ", ".join(Path(f).name for f in fonts))
    random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        line.strip()
        for line in CORPUS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    logger.info("Строк в корпусе: %d", len(lines))

    counter = 0
    for text in lines:
        for _ in range(SAMPLES_PER_LINE):
            counter += 1
            name = f"line_{counter:06d}"
            img = render(text, random.choice(fonts), random.choice(SIZES))
            img.save(OUT_DIR / f"{name}.png")
            (OUT_DIR / f"{name}.gt.txt").write_text(text, encoding="utf-8")
    logger.info("Создано обучающих строк: %d в %s", counter, OUT_DIR)


if __name__ == "__main__":
    main()
