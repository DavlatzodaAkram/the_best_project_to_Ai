# OCR для таджикского текста

Веб-приложение на базе Gradio и Tesseract OCR для распознавания печатного текста на таджикском языке (`tgk`), ведения локального архива документов (SQLite + FTS5), перевода распознанного текста (NLLB-200) и оценки качества распознавания (CER).

## Установка

1. **Установка Tesseract OCR:**
   - **Linux (Debian/Ubuntu):** `sudo apt install tesseract-ocr tesseract-ocr-tgk tesseract-ocr-rus`
   - **Linux (Fedora/RHEL):** `sudo dnf install tesseract tesseract-langpack-tgk tesseract-langpack-rus`
   - **macOS (Homebrew):** `brew install tesseract tesseract-lang`
   - **Windows:** установите Tesseract с [официальной страницы сборок](https://github.com/UB-Mannheim/tesseract/wiki) и добавьте путь к `tesseract.exe` в `PATH`.

2. **Проверка языковых пакетов (`tgk` и `rus`):**
   ```bash
   tesseract --version
   tesseract --list-langs
   ```
   Убедитесь, что в списке присутствуют `tgk` и `rus` (в каталоге `tessdata`).

3. **Установка зависимостей Python:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   # Для CPU-версии PyTorch используйте отдельный индекс:
   pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

## Запуск веб-приложения

```bash
python app.py
```

После запуска интерфейс Gradio доступен по адресу `http://localhost:7860`:
- **Распознавание** — загрузка одного изображения (JPG/PNG до 10 МБ), выбор базовой или дообученной модели, скачивание `.txt` и перевод на русский или английский язык.
- **Пакетная загрузка** — распознавание нескольких изображений и выгрузка всех текстов одним `.zip`-архивом.
- **Архив** — сохранение, полнотекстовый поиск (SQLite FTS5) и удаление распознанных документов в `data/archive.db`.
- **Оценка качества** — расчёт среднего CER на наборе `data/test/`.

## Дообученная модель

Файл дообученной модели Tesseract размещается по пути:

```text
models/tgk_ft.traineddata
```

Если файл `models/tgk_ft.traineddata` ещё не создан, модуль `ocr/recognize.py` пишет предупреждение в лог и автоматически использует базовую модель Tesseract (`tgk`, либо `rus` при отсутствии `tgk`).

## Генерация обучающих строк

Скрипт `make_train_data.py` читает строки из `data/corpus_tgk.txt` и генерирует пары изображений `.png` и эталонных файлов `.gt.txt` в папку `data/train/`:

```bash
python make_train_data.py
```

> **Важное предупреждение о данных (`data/corpus_tgk.txt` и `data/test/`):**  
> Тексты для обучения (`data/corpus_tgk.txt`) и эталонные тексты для тестирования (`data/test/*.txt`) **не должны пересекаться**. Сейчас обе строки в `data/corpus_tgk.txt` совпадают с `data/test/sample1.txt` — перед реальным дообучением модели замените содержимое `data/corpus_tgk.txt` отдельным набором предложений, не входящих в `data/test/`.

## Оценка качества (CER)

В папке `data/test/` хранятся пары «изображение (`.png`/`.jpg`) + одноимённый эталонный текст (`.txt`)». Непечатные примеры без эталона лежат отдельно в `data/examples/`.

Запуск оценки из командной строки:

```bash
python -c "from ocr.metrics import evaluate; print(evaluate('data/test'))"
```

Функция `evaluate('data/test')` возвращает кортеж `(avg_cer_baseline, avg_cer_finetuned)` — средний процент ошибок по символам (CER, %) для базовой и дообученной моделей.
