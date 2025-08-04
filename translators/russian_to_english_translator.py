import logging
import os
from transformers import MarianMTModel, MarianTokenizer

# Настройка логгера
logger = logging.getLogger("MedicalTranslator")
logger.setLevel(logging.INFO)
logger.propagate = False  # 🔒 Предотвращаем дублирование логов

# Вывод в консоль
# Добавляем обработчик, только если его ещё нет
if not logger.handlers:
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter("🔹 %(asctime)s — %(levelname)s — %(message)s", datefmt="%H:%M:%S")
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


class MedicalTranslator:
    def __init__(self, model_name="Helsinki-NLP/opus-mt-ru-en", local_dir=None):
        self.model_name = model_name
        if local_dir and os.path.exists(local_dir):
            logger.info(f"Загружаем модель из локальной директории: {local_dir}")
            self.tokenizer = MarianTokenizer.from_pretrained(local_dir)
            self.model = MarianMTModel.from_pretrained(local_dir)
        else:
            logger.info(f"Скачиваем модель с Hugging Face: {model_name}")
            self.tokenizer = MarianTokenizer.from_pretrained(model_name)
            self.model = MarianMTModel.from_pretrained(model_name)

    def translate(self, text, max_length=512):
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, padding="longest", max_length=max_length
        )
        translated = self.model.generate(**inputs)
        result = self.tokenizer.decode(translated[0], skip_special_tokens=True)
        # logger.info(f"Переведено {len(text)} символов.")
        return result

    def save(self, path="./translator_model"):
        os.makedirs(path, exist_ok=True)
        self.tokenizer.save_pretrained(path)
        self.model.save_pretrained(path)
        logger.info(f"Модель и токенизатор сохранены в: {os.path.abspath(path)}")

    @staticmethod
    def available_directions():
        return {
            "ru→en": "Helsinki-NLP/opus-mt-ru-en",
            "en→ru": "Helsinki-NLP/opus-mt-en-ru"
        }


if __name__ == "__main__":
    from pprint import pprint

    MODELS_DIR = "../models"

    ru_en_path = os.path.join(MODELS_DIR, "translator_ru_en")
    en_ru_path = os.path.join(MODELS_DIR, "translator_en_ru")

    # 🔄 Перевод RU → EN
    if os.path.exists(ru_en_path):
        translator_ru_en = MedicalTranslator(local_dir=ru_en_path)
    else:
        translator_ru_en = MedicalTranslator(model_name="Helsinki-NLP/opus-mt-ru-en")
        translator_ru_en.save(ru_en_path)

    text_ru = "Пациентка жалуется на кашель и температуру в течение трех дней."
    translation_en = translator_ru_en.translate(text_ru)
    pprint({"📘 Перевод RU → EN": translation_en})

    # 🔄 Перевод EN → RU
    if os.path.exists(en_ru_path):
        translator_en_ru = MedicalTranslator(local_dir=en_ru_path)
    else:
        translator_en_ru = MedicalTranslator(model_name="Helsinki-NLP/opus-mt-en-ru")
        translator_en_ru.save(en_ru_path)

    text_en = "The patient complains of cough and fever for the last three days."
    translation_ru = translator_en_ru.translate(text_en)
    pprint({"📗 Перевод EN → RU": translation_ru})
