import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("ICD11_CLIENT_ID")
CLIENT_SECRET = os.getenv("ICD11_CLIENT_SECRET")

TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"


def get_access_token(client_id, client_secret):
    data = {
        "client_id": client_id,
        "client_secret": client_secret,
        "grant_type": "client_credentials",
        "scope": "icdapi_access"
    }
    response = requests.post(TOKEN_URL, data=data)
    response.raise_for_status()
    return response.json()['access_token']


def clean_html(raw_html):
    return re.sub(r"<[^>]+>", "", raw_html).strip()


def get_entity_details(entity_id, token):
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "API-Version": "v2",
        "Accept-Language": "en"
    }
    res = requests.get(entity_id, headers=headers)
    if res.status_code != 200:
        return "нет данных"
    data = res.json()
    definition_data = data.get("definition", "нет данных")
    if isinstance(definition_data, dict):
        return definition_data.get("@value", "нет данных")
    return definition_data


def search_icd11(term, token, top_n=5):
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "API-Version": "v2",
        "Accept-Language": "en"
    }
    search_url = f"https://id.who.int/icd/entity/search?q={term}&useFlexisearch=true"
    res = requests.get(search_url, headers=headers)
    if res.status_code != 200:
        print(f"❌ Ошибка запроса: HTTP {res.status_code}")
        print("Ответ сервера:", res.text)
        return []
    data = res.json()
    results = []
    for entity in data.get("destinationEntities", [])[:top_n]:
        title_data = entity.get("title", "—")
        title = title_data.get("@value", "—") if isinstance(title_data, dict) else title_data
        title = clean_html(title)
        entity_id = entity["id"]
        definition = get_entity_details(entity_id, token)
        results.append({
            "id": entity_id,
            "title": title,
            "definition": definition
        })
    return results


if __name__ == "__main__":
    if not CLIENT_ID or not CLIENT_SECRET:
        raise ValueError("❌ ClientId или ClientSecret не найдены! Проверь .env файл.")
    token = get_access_token(CLIENT_ID, CLIENT_SECRET)
    print("✅ Access Token получен.\n")
    query = input("🔎 Введите симптом или диагноз для поиска в ICD-11: ")
    results = search_icd11(query, token)
    if results:
        print(f"\n🔍 Результаты поиска для: '{query}'\n")
        for idx, item in enumerate(results, 1):
            print(f"{idx}. {item['title']} ({item['id']})")
            if item['definition'] and item['definition'] != "нет данных":
                print(f"   Определение: {item['definition']}\n")
            else:
                print(f"   Определение: нет данных\n")
    else:
        print("⚠️ Нет результатов.")
