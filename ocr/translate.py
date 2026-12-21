"""Перевод распознанного таджикского текста с помощью модели NLLB-200."""
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

MODEL_NAME = "facebook/nllb-200-distilled-600M"


class Translator:
    """
    Класс для ленивой загрузки и кэширования модели NLLB-200.
    Импортирует torch и transformers только при фактическом обращении,
    чтобы модуль загружался даже без установленного PyTorch.
    """

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._device: str = "cpu"
        self._backend_error: Optional[str] = None

    def _load_model(self) -> bool:
        """Ленивая загрузка библиотек и модели."""
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as e:
            self._backend_error = (
                f"Не установлены библиотеки для перевода (torch / transformers): {e}"
            )
            logger.error(self._backend_error)
            return False

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Загрузка модели перевода {MODEL_NAME} на устройство: {self._device}")

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(self._device)
            self._backend_error = None
            logger.info("Модель NLLB-200 успешно загружена и кэширована.")
            return True
        except Exception as e:
            self._backend_error = (
                f"Не удалось загрузить модель {MODEL_NAME}. Проверьте интернет и память: {e}"
            )
            logger.error(self._backend_error)
            self._model = None
            self._tokenizer = None
            return False

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Переводит текст, разбивая его на части для соответствия лимитам модели.
        :param text: Исходный текст.
        :param source_lang: Исходный язык (например, tgk_Cyrl).
        :param target_lang: Целевой язык (rus_Cyrl или eng_Latn).
        :return: Переведенный текст или сообщение об ошибке.
        """
        if self._model is None or self._tokenizer is None:
            reason = self._backend_error or "Проверьте подключение к интернету и ресурсы."
            return f"❌ Ошибка: Модель перевода не загружена. {reason}"

        chunks = text.split("\n\n") if "\n\n" in text else text.split(". ")
        translated_parts = []

        self._tokenizer.src_lang = source_lang
        forced_bos_token_id = self._tokenizer.convert_tokens_to_ids(target_lang)

        for chunk in chunks:
            if not chunk.strip():
                continue
            try:
                inputs = self._tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(self._device)

                translated_tokens = self._model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos_token_id,
                    max_length=150,
                )
                translated_text = self._tokenizer.decode(
                    translated_tokens[0],
                    skip_special_tokens=True,
                )
                translated_parts.append(translated_text)
            except Exception as e:
                logger.error(f"Ошибка при переводе чанка: {e}")
                translated_parts.append(f"[Ошибка перевода чанка: {chunk[:30]}...]")

        return "\n\n".join(translated_parts)


translator_instance = Translator()


def get_translator() -> Translator:
    """Получает экземпляр переводчика, загружая модель при первом вызове."""
    if translator_instance._model is None and translator_instance._tokenizer is None:
        translator_instance._load_model()
    return translator_instance
