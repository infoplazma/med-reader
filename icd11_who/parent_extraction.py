import os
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


def get_entity_full_info(entity_id, token):
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "API-Version": "v2",
        "Accept-Language": "en"
    }
    response = requests.get(entity_id, headers=headers)
    response.raise_for_status()
    return response.json()


def print_entity_info(entity_data):
    title = entity_data.get("title", {}).get("@value", "—")
    definition = entity_data.get("definition", {}).get("@value", "нет определения")
    icd_code = entity_data.get("code", "нет кода")

    print(f"🟢 Название: {title}")
    print(f"🟡 ICD код: {icd_code}")
    print(f"📖 Определение: {definition}")

    # Синонимы (Synonyms / Terms)
    synonyms = entity_data.get("synonyms", [])
    if synonyms:
        print("🗂️ Синонимы:")
        for synonym in synonyms:
            print(f"  - {synonym.get('@value', '—')}")
    else:
        print("🗂️ Синонимы: нет")

    # Родительские классы (Parents)
    parents = entity_data.get("parents", [])
    if parents:
        print("🔗 Родительские классы:")
        for parent in parents:
            parent_title = parent.get("title", {}).get("@value", "—")
            parent_id = parent.get("id", "—")
            print(f"  - {parent_title} ({parent_id})")
    else:
        print("🔗 Родительские классы: нет")


# ------------------- Основной запуск -------------------
if __name__ == "__main__":
    token = get_access_token(CLIENT_ID, CLIENT_SECRET)
    print("✅ Access Token получен.\n")

    # Пример ID: 1083127119 (Functions of coughing)
    entity_id = "http://id.who.int/icd/entity/145723401"

    entity_data = get_entity_full_info(entity_id, token)
    print_entity_info(entity_data)
