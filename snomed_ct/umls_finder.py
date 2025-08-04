import os
import requests
from dotenv import load_dotenv

load_dotenv()
UMLS_API_KEY = os.getenv("UMLS_API_KEY")

AUTH_ENDPOINT = "https://utslogin.nlm.nih.gov/cas/v1/api-key"
SERVICE = "http://umlsks.nlm.nih.gov"


def get_new_ticket(api_key=UMLS_API_KEY):
    """
    Получает одноразовый service ticket для UMLS REST API
    """
    # 1. Получаем TGT
    response = requests.post(AUTH_ENDPOINT, data={"apikey": api_key})
    if response.status_code != 201:
        raise Exception("Auth failed")
    tgt = response.headers["location"]

    # 2. Получаем одноразовый ticket
    st_response = requests.post(tgt, data={"service": SERVICE})
    if st_response.status_code != 200:
        raise Exception("Ticket request failed")
    return st_response.text.strip()


def get_cui(term: str) -> str:
    """
    Возвращает CUI для заданного термина
    """
    ticket = get_new_ticket()
    search_url = "https://uts-ws.nlm.nih.gov/rest/search/current"
    params = {
        "string": term,
        "ticket": ticket,
        "pageSize": 1
    }
    resp = requests.get(search_url, params=params)
    results = resp.json().get("result", {}).get("results", [])
    if not results:
        raise ValueError(f"CUI not found for: {term}")
    return results[0]["ui"]


def get_related_cuis(cui: str, rel_types=None):
    """
    Получает связанные CUI для заданного CUI (по отношению: has manifestation, finding и т.д.)
    """
    if rel_types is None:
        rel_types = {"has_manifestation", "has_finding", "associated_with"}

    ticket = get_new_ticket()
    rel_url = f"https://uts-ws.nlm.nih.gov/rest/content/current/CUI/{cui}/relations"
    params = {"ticket": ticket}
    rel_resp = requests.get(rel_url, params=params)

    if rel_resp.status_code != 200:
        raise Exception(f"Relation request failed: {rel_resp.status_code}")

    data = rel_resp.json()
    if "result" not in data:
        raise Exception(f"Unexpected response: {data}")

    symptoms = []
    for r in data["result"]:
        rel = r.get("relationLabel", "").lower()
        if rel in rel_types:
            symptoms.append({
                "cui": r.get("relatedId"),
                "name": r.get("relatedName"),
                "relation": rel
            })

    print("\n🔍 All available relations for CUI", cui)
    for r in data["result"]:
        print(f"- {r.get('relationLabel')} → {r.get('relatedName')} ({r.get('relatedId')})")

    return symptoms


# --- Использование ---
if __name__ == "__main__":
    term = "influenza"
    cui = get_cui(term)
    print(f"🧬 Found CUI for '{term}': {cui}")

    symptoms = get_related_cuis(cui)
    print(f"\n📋 Symptoms related to '{term}':\n")
    for s in symptoms:
        print(f"{s['relation'].upper():<20} → {s['name']} ({s['cui']})")
