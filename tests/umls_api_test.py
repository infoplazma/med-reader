import os
import re
import requests
from dotenv import load_dotenv

load_dotenv()

UMLS_API_KEY = os.getenv("UMLS_API_KEY")
AUTH_ENDPOINT = "https://utslogin.nlm.nih.gov/cas/v1/api-key"

# 1. Получаем TGT (Ticket Granting Ticket)
params = {'apikey': UMLS_API_KEY}
response = requests.post(AUTH_ENDPOINT, data=params)

# Извлекаем URL из ответа (там находится TGT-ссылка)
tgt_url = re.search(r'action="(.+?)"', response.text).group(1)

# 2. Получаем одноразовый Service Ticket (ST)
service = "http://umlsks.nlm.nih.gov"
st_response = requests.post(tgt_url, data={'service': service})
service_ticket = st_response.text

# 3. Используем ST для доступа к API (например, поиск по термину)
search_term = "hypertension"
r = requests.get(
    f"https://uts-ws.nlm.nih.gov/rest/search/current?string={search_term}&ticket={service_ticket}"
)

print(r.json())
