import os
import requests
import json
from time import sleep
from dotenv import load_dotenv
from core.utils import custom_print


load_dotenv()
# Настройки
API_KEY = os.getenv("PUBMED_API_KEY")  # Замените на ваш API Key (или оставьте пустым)
BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
DB = "pubmed"
QUERY = "Adenoviral infection AND Symptoms AND Diagnosis"  # Поисковой запрос
RETMAX = 10  # Количество возвращаемых статей
EMAIL = os.getenv("EMAIL")  # Ваш email (требуется NCBI)

# Шаг 1: Поиск статей (esearch)
esearch_url = f"{BASE_URL}esearch.fcgi"
esearch_params = {
    "db": DB,
    "term": QUERY,
    "retmax": RETMAX,
    "retmode": "json",  # Формат ответа: JSON
    "usehistory": "y",  # Сохраняет результаты на сервере
    "email": EMAIL,
    "api_key": API_KEY if API_KEY else None
}

response = requests.get(esearch_url, params=esearch_params)
custom_print("response:", response.text)
esearch_data = response.json()

# Извлечение WebEnv и QueryKey для дальнейших запросов
webenv = esearch_data["esearchresult"]["webenv"]
query_key = esearch_data["esearchresult"]["querykey"]
pmids = esearch_data["esearchresult"]["idlist"]

print(f"Найдено PMIDs: {pmids}")

# Шаг 2: Получение метаданных и абстрактов (efetch)
efetch_url = f"{BASE_URL}efetch.fcgi"
articles = []

for pmid in pmids:
    efetch_params = {
        "db": DB,
        "id": pmid,
        "retmode": "xml",  # Формат: XML (можно также "text" для абстракта)
        "rettype": "abstract",
        "webenv": webenv,
        "query_key": query_key,
        "email": EMAIL,
        "api_key": API_KEY if API_KEY else None
    }

    response = requests.get(efetch_url, params=efetch_params)

    # Парсинг XML (используем простой подход для извлечения абстракта)
    from xml.etree import ElementTree as ET

    root = ET.fromstring(response.content)

    article_data = {
        "pmid": pmid,
        "title": "",
        "abstract": "",
        "authors": [],
        "journal": ""
    }

    # Извлечение заголовка
    title = root.find(".//ArticleTitle")
    if title is not None:
        article_data["title"] = title.text

    # Извлечение абстракта
    abstract = root.find(".//AbstractText")
    if abstract is not None:
        article_data["abstract"] = abstract.text

    # Извлечение авторов
    authors = root.findall(".//Author")
    for author in authors:
        last_name = author.find("LastName")
        initials = author.find("Initials")
        if last_name is not None and initials is not None:
            article_data["authors"].append(f"{last_name.text} {initials.text}")

    # Извлечение журнала
    journal = root.find(".//Journal/Title")
    if journal is not None:
        article_data["journal"] = journal.text

    articles.append(article_data)

    # Задержка, чтобы не превысить лимит запросов
    sleep(0.34 if not API_KEY else 0.1)

# Шаг 3: Сохранение результатов
with open("pubmed_articles.json", "w", encoding="utf-8") as f:
    json.dump(articles, f, indent=2, ensure_ascii=False)

print("Статьи сохранены в pubmed_articles.json")