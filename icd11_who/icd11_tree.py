import os
import requests
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("ICD11_CLIENT_ID")
CLIENT_SECRET = os.getenv("ICD11_CLIENT_SECRET")

TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
RELEASES_URL = "https://id.who.int/icd/release/11"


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


def get_latest_release_version(token):
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "API-Version": "v2",
        "Accept-Language": "en"
    }
    response = requests.get(RELEASES_URL, headers=headers)
    response.raise_for_status()
    data = response.json()
    release_id = data.get("releaseId", None)
    if not release_id:
        raise ValueError("❌ Не удалось определить версию ICD-11.")
    return release_id


def get_root_children(token, release_version):
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {token}",
        "API-Version": "v2",
        "Accept-Language": "en"
    }
    root_url = f"https://id.who.int/icd/release/11/{release_version}/mms/child"
    res = requests.get(root_url, headers=headers)
    res.raise_for_status()
    return res.json()


# ---------------- Основной запуск ----------------
if __name__ == "__main__":
    token = get_access_token(CLIENT_ID, CLIENT_SECRET)
    print("✅ Access Token получен.\n")

    release_version = get_latest_release_version(token)
    print(f"📦 Актуальная версия ICD-11: {release_version}\n")

    print("🌳 ICD-11 структура (категории, симптомы, extension codes):\n")
    root_children = get_root_children(token, release_version)

    for child in root_children:
        title = child.get("title", {}).get("@value", "—")
        code = child.get("code", "нет кода")
        print(f"📂 {title} (Code: {code})")
