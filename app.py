import logging
from pathlib import Path
import tempfile
from typing import List, Dict, Any, Tuple
import zipfile

import gradio as gr
import gradio.routes as _gradio_routes
from PIL import Image

# Совместимость Gradio 4.20.1 со Starlette >= 1.0 (изменён порядок аргументов TemplateResponse)
_orig_template_response = _gradio_routes.templates.TemplateResponse


def _compat_template_response(*args, **kwargs):
    if (
        len(args) >= 2
        and isinstance(args[0], str)
        and isinstance(args[1], dict)
        and "request" in args[1]
    ):
        name, context, *rest = args
        return _orig_template_response(context["request"], name, context, *rest, **kwargs)
    return _orig_template_response(*args, **kwargs)


_gradio_routes.templates.TemplateResponse = _compat_template_response

# Логирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("app")

# Импорты модулей OCR
try:
    from ocr.preprocess import load_image, preprocess_image
    from ocr.recognize import recognize_baseline, recognize_finetuned
    from ocr.metrics import evaluate
    from ocr.translate import get_translator
    from ocr.archive import save_document, search, list_documents, delete_document
except ImportError as e:
    logger.critical(f"КРИТИЧЕСКАЯ ОШИБКА ИМПОРТА: {e}. Проверьте структуру проекта.")
    raise

# --- Константы ---
BASE_DIR = Path(__file__).resolve().parent
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
TEST_DATA_PATH = BASE_DIR / "data" / "test"
TEMP_ZIP_DIR = BASE_DIR / "temp_zip_files"


# --- Функции обработки ---

def _prepare_txt_download(text: str, stem: str = "recognized") -> gr.DownloadButton:
    """Сохраняет распознанный текст во временный .txt файл для кнопки скачивания."""
    if not text:
        return gr.DownloadButton(value=None, interactive=False)
    TEMP_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    safe_stem = Path(stem).stem or "recognized"
    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f"{safe_stem}_",
        suffix=".txt",
        dir=TEMP_ZIP_DIR,
        delete=False,
    )
    with tmp_file as f:
        f.write(text)
    return gr.DownloadButton(value=tmp_file.name, interactive=True)


def process_and_recognize(
    image_file: str | Path | None,
    use_finetuned: bool,
    save_to_archive: bool,
) -> Tuple[Image.Image | None, str, float, int, gr.DownloadButton]:
    """
    Основная функция обработки изображения и распознавания.
    Возвращает изображение, текст, уверенность, ID в архиве и состояние кнопки скачивания.
    """
    if not image_file:
        raise gr.Error("Пожалуйста, загрузите изображение.")

    file_path = Path(image_file)
    if not file_path.is_file():
        raise gr.Error("Файл не найден.")

    if file_path.stat().st_size > MAX_FILE_SIZE_BYTES:
        raise gr.Error(f"Файл слишком большой. Максимальный размер: {MAX_FILE_SIZE_MB} МБ.")

    input_image_pil = load_image(file_path)
    if input_image_pil is None:
        raise gr.Error("Неподдерживаемый или поврежденный формат файла (только JPG/PNG).")

    processed_np = preprocess_image(input_image_pil)
    if processed_np is None:
        raise gr.Error("Не удалось выполнить предобработку изображения.")

    try:
        if use_finetuned:
            text, confidence = recognize_finetuned(processed_np)
            model_name = "Finetuned"
        else:
            text, confidence = recognize_baseline(processed_np)
            model_name = "Baseline"
    except Exception as e:
        logger.error(f"Ошибка распознавания: {e}")
        raise gr.Error(f"Ошибка распознавания: {e}")

    archive_id = -1
    if save_to_archive:
        try:
            archive_id = save_document(file_path.name, model_name, confidence, text)
        except Exception as e:
            logger.error(f"Не удалось сохранить документ в БД: {e}")
            archive_id = -1

    download_update = _prepare_txt_download(text, file_path.stem)
    return input_image_pil, text, confidence, archive_id, download_update


# --- Функции интерфейса ---

def run_evaluation() -> str:
    """Запускает оценку качества."""
    try:
        avg_b, avg_f = evaluate(TEST_DATA_PATH)
        return (
            f"Средний CER (Базовый): {avg_b:.2f}%\n\n"
            f"Средний CER (Дообученная): {avg_f:.2f}%"
        )
    except Exception as e:
        return f"Ошибка при запуске оценки качества: {e}. Проверьте папку {TEST_DATA_PATH}."


def translate_text(text: str, target_lang: str) -> str:
    """Переводит текст из таджикского."""
    if not text or not text.strip():
        return "Пожалуйста, введите распознанный текст для перевода."

    translator = get_translator()
    source_lang = "tgk_Cyrl"

    try:
        return translator.translate(text, source_lang, target_lang)
    except Exception as e:
        logger.error(f"Ошибка при переводе: {e}")
        return "❌ Ошибка перевода. Убедитесь, что модель загрузилась и есть интернет."


def search_archive(query: str) -> List[Any]:
    """Ищет документы в архиве."""
    if not query or not query.strip():
        return list_documents()
    return search(query)


def list_archive() -> List[Any]:
    """Получает список всех документов."""
    return list_documents()


def delete_archive_document(doc_id: float | int | None) -> str:
    """Удаляет документ по ID."""
    if doc_id is None:
        return "❌ Укажите корректный ID документа."
    doc_id_int = int(doc_id)
    if delete_document(doc_id_int):
        return f"✅ Документ ID {doc_id_int} успешно удален."
    return f"❌ Не удалось удалить документ ID {doc_id_int}. Возможно, он не существует или произошла ошибка БД."


def build_zip_archive(results: List[Dict[str, Any]]) -> gr.DownloadButton:
    """Создает один ZIP-архив с полными распознанными текстами и обновляет кнопку скачивания."""
    valid_items = [
        r for r in (results or [])
        if r.get("status") == "Успешно" and "name" in r
    ]
    if not valid_items:
        return gr.DownloadButton(value=None, interactive=False)

    TEMP_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = tempfile.NamedTemporaryFile(
        prefix="ocr_batch_",
        suffix=".zip",
        dir=TEMP_ZIP_DIR,
        delete=False,
    )
    tmp_zip.close()

    used_names: Dict[str, int] = {}
    with zipfile.ZipFile(tmp_zip.name, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in valid_items:
            stem = Path(item["name"]).stem
            arc_name = f"{stem}.txt"
            if arc_name in used_names:
                used_names[arc_name] += 1
                arc_name = f"{stem}_{used_names[arc_name]}.txt"
            else:
                used_names[arc_name] = 0
            full_text = item.get("text", "")
            zf.writestr(arc_name, full_text.encode("utf-8"))

    return gr.DownloadButton(value=tmp_zip.name, interactive=True)


def process_batch(
    file_list: List[str | Path] | None,
    use_finetuned: bool,
    save_to_archive: bool,
) -> Tuple[List[List[Any]], List[Dict[str, Any]], gr.DownloadButton]:
    """
    Обрабатывает список файлов в пакетном режиме.
    Возвращает строки таблицы (список списков), полные результаты в State и обновление кнопки ZIP.
    """
    if not file_list:
        raise gr.Error("Пожалуйста, загрузите хотя бы одно изображение.")

    table_rows: List[List[Any]] = []
    full_results: List[Dict[str, Any]] = []

    for image_file in file_list:
        if not image_file:
            table_rows.append(["Неизвестный файл", "Ошибка: нет файла", 0.0, ""])
            continue

        file_path = Path(image_file)
        file_name = file_path.name

        try:
            if not file_path.is_file():
                raise ValueError("Файл не найден.")

            if file_path.stat().st_size > MAX_FILE_SIZE_BYTES:
                raise ValueError(f"Превышен лимит {MAX_FILE_SIZE_MB} МБ.")

            input_image_pil = load_image(file_path)
            if input_image_pil is None:
                raise ValueError("Неподдерживаемый или поврежденный формат.")

            processed_np = preprocess_image(input_image_pil)
            if processed_np is None:
                raise ValueError("Не удалось выполнить предобработку.")

            if use_finetuned:
                text, confidence = recognize_finetuned(processed_np)
                model_name = "Finetuned"
            else:
                text, confidence = recognize_baseline(processed_np)
                model_name = "Baseline"

            if save_to_archive:
                save_document(file_name, model_name, confidence, text)

            preview = text[:100].replace("\n", " ") + ("..." if len(text) > 100 else "")
            table_rows.append([file_name, "Успешно", confidence, preview])
            full_results.append(
                {
                    "name": file_name,
                    "status": "Успешно",
                    "confidence": confidence,
                    "text": text,
                    "text_preview": preview,
                }
            )
        except Exception as e:
            err_msg = f"Ошибка: {e}"
            table_rows.append([file_name, err_msg, 0.0, ""])
            full_results.append(
                {
                    "name": file_name,
                    "status": err_msg,
                    "confidence": 0.0,
                    "text": "",
                    "text_preview": "",
                }
            )

    zip_btn_update = build_zip_archive(full_results)
    return table_rows, full_results, zip_btn_update


# --- Оформление интерфейса (Тема и CSS) ---

NAVY_ACCENT = gr.themes.Color(
    c50="#EFF6FF",
    c100="#DBEAFE",
    c200="#BFDBFE",
    c300="#93C5FD",
    c400="#60A5FA",
    c500="#1D4ED8",
    c600="#1E3A8A",
    c700="#1E3A8A",
    c800="#172554",
    c900="#0F172A",
    c950="#0B1120",
    name="navy_accent",
)

APP_THEME = gr.themes.Soft(
    primary_hue=NAVY_ACCENT,
    secondary_hue=gr.themes.colors.slate,
    neutral_hue=gr.themes.colors.slate,
    text_size=gr.themes.sizes.text_lg,
    radius_size=gr.themes.sizes.radius_lg,
    spacing_size=gr.themes.sizes.spacing_md,
    font=[gr.themes.GoogleFont("Noto Sans"), "Noto Sans", "DejaVu Sans", "Liberation Sans", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("Noto Sans Mono"), "DejaVu Sans Mono", "Liberation Mono", "monospace"],
).set(
    body_background_fill="#FFFFFF",
    body_background_fill_dark="#FFFFFF",
    body_text_color="#111827",
    body_text_color_dark="#111827",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#475569",
    body_text_size="16px",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F8FAFC",
    background_fill_secondary_dark="#F8FAFC",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#D1D5DB",
    block_border_color_dark="#D1D5DB",
    block_border_width="1px",
    block_border_width_dark="1px",
    block_radius="12px",
    block_shadow="0 1px 2px rgba(15, 23, 42, 0.05)",
    block_shadow_dark="0 1px 2px rgba(15, 23, 42, 0.05)",
    block_label_background_fill="#F1F5F9",
    block_label_background_fill_dark="#F1F5F9",
    block_label_text_color="#1E293B",
    block_label_text_color_dark="#1E293B",
    block_title_text_color="#0F172A",
    block_title_text_color_dark="#0F172A",
    panel_background_fill="#F8FAFC",
    panel_background_fill_dark="#F8FAFC",
    panel_border_color="#D1D5DB",
    panel_border_color_dark="#D1D5DB",
    code_background_fill="#F1F5F9",
    code_background_fill_dark="#F1F5F9",
    stat_background_fill="#DBEAFE",
    stat_background_fill_dark="#DBEAFE",
    border_color_primary="#D1D5DB",
    border_color_primary_dark="#D1D5DB",
    border_color_accent="#1E3A8A",
    border_color_accent_dark="#1E3A8A",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_border_color="#CBD5E1",
    input_border_color_dark="#CBD5E1",
    input_border_color_focus="#1E3A8A",
    input_border_color_focus_dark="#1E3A8A",
    checkbox_background_color="#FFFFFF",
    checkbox_background_color_dark="#FFFFFF",
    checkbox_background_color_selected="#1E3A8A",
    checkbox_background_color_selected_dark="#1E3A8A",
    checkbox_border_color="#94A3B8",
    checkbox_border_color_dark="#94A3B8",
    checkbox_border_color_selected="#1E3A8A",
    checkbox_border_color_selected_dark="#1E3A8A",
    checkbox_label_background_fill="#FFFFFF",
    checkbox_label_background_fill_dark="#FFFFFF",
    checkbox_label_background_fill_selected="#EFF6FF",
    checkbox_label_background_fill_selected_dark="#EFF6FF",
    checkbox_label_text_color="#1F2937",
    checkbox_label_text_color_dark="#1F2937",
    checkbox_label_text_color_selected="#1E3A8A",
    checkbox_label_text_color_selected_dark="#1E3A8A",
    table_border_color="#D1D5DB",
    table_border_color_dark="#D1D5DB",
    table_even_background_fill="#F8FAFC",
    table_even_background_fill_dark="#F8FAFC",
    table_odd_background_fill="#FFFFFF",
    table_odd_background_fill_dark="#FFFFFF",
    button_primary_background_fill="#1E3A8A",
    button_primary_background_fill_dark="#1E3A8A",
    button_primary_background_fill_hover="#1E40AF",
    button_primary_background_fill_hover_dark="#1E40AF",
    button_primary_border_color="#1E3A8A",
    button_primary_border_color_dark="#1E3A8A",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill="#F3F4F6",
    button_secondary_background_fill_dark="#F3F4F6",
    button_secondary_background_fill_hover="#E5E7EB",
    button_secondary_background_fill_hover_dark="#E5E7EB",
    button_secondary_border_color="#D1D5DB",
    button_secondary_border_color_dark="#D1D5DB",
    button_secondary_border_color_hover="#9CA3AF",
    button_secondary_border_color_hover_dark="#9CA3AF",
    button_secondary_text_color="#1F2937",
    button_secondary_text_color_dark="#1F2937",
)

CUSTOM_CSS = """
html, body {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    font-family: 'Noto Sans', 'DejaVu Sans', 'Liberation Sans', system-ui, -apple-system, sans-serif !important;
    font-size: 16px !important;
}

.gradio-container {
    max-width: 1100px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 24px 24px 32px !important;
    background-color: #FFFFFF !important;
    color: #111827 !important;
    font-size: 16px !important;
    box-sizing: border-box !important;
}

.gradio-container p,
.gradio-container span,
.gradio-container label,
.gradio-container input,
.gradio-container button,
.gradio-container td,
.gradio-container th,
.gradio-container .prose {
    font-size: 16px;
}

/* Шапка страницы */
.app-header {
    background-color: #FFFFFF;
    border: 1px solid #D1D5DB;
    border-left: 5px solid #1E3A8A;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}

.app-header h1 {
    margin: 0 0 6px 0 !important;
    font-size: 28px !important;
    line-height: 1.25 !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}

.app-header .app-subtitle {
    margin: 0 0 12px 0 !important;
    font-size: 17px !important;
    line-height: 1.45 !important;
    color: #334155 !important;
}

.app-header .app-model-meta {
    display: inline-block;
    margin: 0 !important;
    padding: 6px 12px;
    background-color: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    font-size: 16px !important;
    font-weight: 600;
    color: #1E3A8A !important;
}

/* Панель общих параметров */
.settings-bar {
    background-color: #F8FAFC !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 12px !important;
    padding: 12px 18px !important;
    margin-bottom: 16px !important;
    align-items: center !important;
    gap: 16px !important;
}

.settings-bar > .form,
.ocr-card > .form {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}

.gradio-container .tabitem {
    border: none !important;
    padding: 4px 0 0 0 !important;
    background: transparent !important;
}

.gradio-container code {
    background-color: #F1F5F9 !important;
    color: #1E3A8A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 6px !important;
    padding: 2px 6px !important;
    font-size: 15px !important;
}

/* Карточки-блоки */
.ocr-card {
    background-color: #FFFFFF !important;
    border: 1px solid #D1D5DB !important;
    border-radius: 12px !important;
    padding: 20px !important;
    gap: 14px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important;
}

.section-heading {
    margin: 0 0 4px 0 !important;
}

.section-heading h3 {
    margin: 0 !important;
    padding-bottom: 8px !important;
    border-bottom: 1px solid #E5E7EB !important;
    font-size: 19px !important;
    font-weight: 700 !important;
    color: #1E3A8A !important;
}

.section-note {
    margin: 0 !important;
    color: #475569 !important;
    font-size: 16px !important;
}

/* Вкладки */
.tabs > .tab-nav {
    border-bottom: 2px solid #E5E7EB !important;
    margin-bottom: 16px !important;
    gap: 6px !important;
}

.tabs > .tab-nav > button {
    font-size: 16px !important;
    font-weight: 600 !important;
    padding: 10px 18px !important;
    color: #475569 !important;
    border-radius: 8px 8px 0 0 !important;
}

.tabs > .tab-nav > button.selected {
    color: #1E3A8A !important;
    border-bottom: 3px solid #1E3A8A !important;
    background-color: #F8FAFC !important;
}

/* Поле распознанного текста и перевода (поддержка ҳ, ҷ, ӯ, ӣ, қ, ғ) */
#recognized-text textarea,
#translation-text textarea {
    font-family: 'Noto Sans', 'DejaVu Sans', 'Liberation Sans', sans-serif !important;
    font-size: 17px !important;
    line-height: 1.6 !important;
    color: #0F172A !important;
    background-color: #FFFFFF !important;
    white-space: pre-wrap !important;
    word-wrap: break-word !important;
    overflow-wrap: anywhere !important;
}

/* Кнопки */
button.primary {
    background: #1E3A8A !important;
    border: 1px solid #1E3A8A !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
}

button.primary:hover {
    background: #1E40AF !important;
    border-color: #1E40AF !important;
}

button.secondary {
    background: #F3F4F6 !important;
    border: 1px solid #D1D5DB !important;
    color: #1F2937 !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    min-height: 44px !important;
}

button.secondary:hover {
    background: #E5E7EB !important;
    border-color: #9CA3AF !important;
}

/* Блок результата оценки качества */
#eval-result {
    background-color: #F8FAFC;
    border: 1px solid #D1D5DB;
    border-radius: 10px;
    padding: 16px 18px;
    font-size: 17px !important;
}

/* Выравнивание строки удаления в архиве */
.archive-delete-row {
    align-items: flex-end !important;
}

/* Футер */
footer {
    display: none !important;
}

.app-footer {
    margin-top: 28px;
    padding-top: 16px;
    border-top: 1px solid #D1D5DB;
    text-align: center;
    font-size: 16px !important;
    color: #475569 !important;
}

/* Адаптивность для ноутбуков и узких экранов */
@media (max-width: 900px) {
    .gradio-container {
        padding: 16px 14px 24px !important;
    }

    .main-ocr-row {
        flex-direction: column !important;
    }

    .app-header {
        padding: 16px 18px;
    }

    .app-header h1 {
        font-size: 24px !important;
    }

    .ocr-card {
        padding: 16px !important;
    }
}
"""


# --- Gradio Interface ---

with gr.Blocks(
    title="OCR для таджикского текста",
    theme=APP_THEME,
    css=CUSTOM_CSS,
) as demo:
    gr.HTML(
        """
        <div class="app-header">
            <h1>OCR для таджикского текста</h1>
            <p class="app-subtitle">Веб-система оптического распознавания и оцифровки печатных документов на таджикском языке</p>
            <p class="app-model-meta">Модель: Tesseract 5.3.4, языки tgk / rus</p>
        </div>
        """
    )

    single_archive_id_state = gr.State(-1)
    batch_results_state = gr.State([])

    with gr.Row(elem_classes=["settings-bar"]):
        use_finetuned_toggle = gr.Radio(
            choices=[("Базовый Tesseract", False), ("Дообученная модель", True)],
            value=False,
            label="Модель распознавания",
            scale=2,
            min_width=320,
        )
        save_archive_checkbox = gr.Checkbox(
            label="Сохранить в архив",
            scale=1,
            min_width=220,
        )

    with gr.Tabs(elem_classes=["tabs"]):
        # ----------------------------------------------------
        # Вкладка 1: Распознавание
        # ----------------------------------------------------
        with gr.Tab("Распознавание"):
            with gr.Row(elem_classes=["main-ocr-row"]):
                with gr.Column(scale=5, min_width=320):
                    with gr.Column(elem_classes=["ocr-card"]):
                        gr.Markdown("### 1. Загрузка", elem_classes=["section-heading"])
                        single_file_input = gr.File(
                            label="Файл изображения (JPG, PNG, до 10 МБ)",
                            file_types=["image"],
                            type="filepath",
                        )
                        process_btn = gr.Button("Распознать", variant="primary")
                        image_output = gr.Image(
                            label="Исходное изображение",
                            type="pil",
                            height=280,
                        )

                with gr.Column(scale=7, min_width=380):
                    with gr.Column(elem_classes=["ocr-card"]):
                        gr.Markdown("### 2. Результат", elem_classes=["section-heading"])
                        text_output = gr.Textbox(
                            label="Распознанный текст (UTF-8)",
                            lines=11,
                            max_lines=22,
                            show_copy_button=True,
                            placeholder="Загрузите изображение и нажмите «Распознать»...",
                            elem_id="recognized-text",
                        )
                        confidence_output = gr.Number(
                            label="Уверенность модели (%)",
                            precision=2,
                            interactive=False,
                        )

                    with gr.Column(elem_classes=["ocr-card"]):
                        gr.Markdown("### 3. Скачать", elem_classes=["section-heading"])
                        download_btn = gr.DownloadButton(
                            "Скачать .txt",
                            variant="secondary",
                            interactive=False,
                        )

                    with gr.Column(elem_classes=["ocr-card"]):
                        gr.Markdown("### Перевод текста", elem_classes=["section-heading"])
                        with gr.Row():
                            translation_target = gr.Radio(
                                choices=[("Русский", "rus_Cyrl"), ("Английский", "eng_Latn")],
                                value="rus_Cyrl",
                                label="Язык перевода",
                                scale=2,
                            )
                            translate_btn = gr.Button(
                                "Перевести",
                                variant="secondary",
                                scale=1,
                            )
                        translation_output = gr.Textbox(
                            label="Перевод",
                            lines=5,
                            interactive=False,
                            elem_id="translation-text",
                        )

        # ----------------------------------------------------
        # Вкладка 2: Пакетная обработка
        # ----------------------------------------------------
        with gr.Tab("Пакетная обработка"):
            with gr.Column(elem_classes=["ocr-card"]):
                gr.Markdown("### Пакетная обработка", elem_classes=["section-heading"])
                batch_file_input = gr.File(
                    label="Файлы изображений (несколько JPG / PNG, до 10 МБ каждый)",
                    file_types=["image"],
                    file_count="multiple",
                    type="filepath",
                )
                with gr.Row():
                    batch_btn = gr.Button("Обработать пакет", variant="primary")
                    batch_zip_btn = gr.DownloadButton(
                        "Скачать .zip",
                        variant="secondary",
                        interactive=False,
                    )

                batch_output_table = gr.Dataframe(
                    headers=["Имя файла", "Статус", "Уверенность", "Предпросмотр (100 симв)"],
                    datatype=["str", "str", "number", "str"],
                    interactive=False,
                    wrap=True,
                )

        # ----------------------------------------------------
        # Вкладка 3: Архив
        # ----------------------------------------------------
        with gr.Tab("Архив"):
            with gr.Column(elem_classes=["ocr-card"]):
                gr.Markdown("### Архив документов", elem_classes=["section-heading"])
                search_input = gr.Textbox(
                    label="Поиск по тексту (таджикский)",
                    placeholder="Введите слово или фразу для полнотекстового поиска...",
                    lines=1,
                )
                with gr.Row():
                    search_btn = gr.Button("Найти", variant="primary")
                    list_btn = gr.Button("Показать все", variant="secondary")

                archive_results_table = gr.Dataframe(
                    headers=["ID", "Имя файла", "Модель", "Уверенность", "Текст"],
                    datatype=["number", "str", "str", "number", "str"],
                    interactive=False,
                    row_count=5,
                    wrap=True,
                )

                with gr.Row(elem_classes=["archive-delete-row"]):
                    delete_id_input = gr.Number(
                        label="ID записи для удаления",
                        precision=0,
                        interactive=True,
                        scale=2,
                    )
                    delete_btn = gr.Button("Удалить", variant="secondary", scale=1)
                delete_status = gr.Markdown(value="")

        # ----------------------------------------------------
        # Вкладка 4: Оценка качества
        # ----------------------------------------------------
        with gr.Tab("Оценка качества"):
            with gr.Column(elem_classes=["ocr-card"]):
                gr.Markdown("### Оценка качества", elem_classes=["section-heading"])
                gr.Markdown(
                    "Расчёт средней символьной ошибки (CER) для базовой и дообученной моделей на тестовом наборе `data/test/`.",
                    elem_classes=["section-note"],
                )
                eval_btn = gr.Button("Запустить оценку", variant="primary")
                eval_output = gr.Markdown(
                    value="Нажмите «Запустить оценку», чтобы выполнить расчёт на контрольной выборке.",
                    elem_id="eval-result",
                )

    gr.HTML(
        '<div class="app-footer">Проект для конкурса “Лучший проект в области ИИ – 2026”</div>'
    )

    # --- Обработчики событий ---

    # 1. Распознавание
    process_btn.click(
        fn=process_and_recognize,
        inputs=[single_file_input, use_finetuned_toggle, save_archive_checkbox],
        outputs=[
            image_output,
            text_output,
            confidence_output,
            single_archive_id_state,
            download_btn,
        ],
        api_name="process_single_image",
    )

    # 2. Перевод
    translate_btn.click(
        fn=translate_text,
        inputs=[text_output, translation_target],
        outputs=[translation_output],
    )

    # 3. Пакетная обработка
    batch_btn.click(
        fn=process_batch,
        inputs=[batch_file_input, use_finetuned_toggle, save_archive_checkbox],
        outputs=[batch_output_table, batch_results_state, batch_zip_btn],
    )

    # 4. Архив
    search_btn.click(fn=search_archive, inputs=[search_input], outputs=archive_results_table)
    list_btn.click(fn=list_archive, inputs=[], outputs=archive_results_table)
    delete_btn.click(
        fn=delete_archive_document,
        inputs=[delete_id_input],
        outputs=[delete_status],
    )

    # 5. Оценка
    eval_btn.click(fn=run_evaluation, inputs=[], outputs=eval_output)


if __name__ == "__main__":
    TEMP_ZIP_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Запуск Gradio веб-приложения...")
    demo.launch(allowed_paths=[str(TEMP_ZIP_DIR)])
