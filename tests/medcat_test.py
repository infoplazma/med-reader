import requests
from medcat.cat import CAT
from medcat.cdb import CDB
from medcat.vocab import Vocab
import os


# Функция для загрузки файла по URL
def download_file(url, local_path):
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(local_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    else:
        raise Exception(f"Не удалось скачать файл: {url}")


# Пути для локального сохранения файлов
vocab_path = "vocab.dat"
cdb_path = "cdb.dat"

# URLs файлов
vocab_url = "https://s3.eu-west-1.amazonaws.com/medcat/vocab.dat"
cdb_url = "https://s3.eu-west-1.amazonaws.com/medcat/cdb.dat"

# Загрузка файлов, если они еще не существуют
if not os.path.exists(vocab_path):
    print("Загрузка vocab.dat...")
    download_file(vocab_url, vocab_path)

if not os.path.exists(cdb_path):
    print("Загрузка cdb.dat...")
    download_file(cdb_url, cdb_path)

# Загрузка моделей
vocab = Vocab.load(vocab_path)
cdb = CDB.load(cdb_path)

# Инициализация CAT
cat = CAT(cdb=cdb, vocab=vocab)

# Тестовый текст
text = "Patient has pneumonia and is on antibiotic therapy. Complains of dyspnea."

# Обработка текста
doc = cat.get_entities(text)
print(doc)