

## ▶️ Шаг 1: Запусти MongoDB

Открой терминал в папке с `docker-compose.yml` и выполни:

```bash
docker-compose up -d
```

Проверь, что контейнер запустился:

```bash
docker-compose ps
```

---

## 🛑 Шаг 2: Остановка MongoDB

Чтобы остановить:

```bash
docker-compose down
```

Если хочешь при этом удалить volume (все данные исчезнут!):

```bash
docker-compose down -v
```

---

## 🐍 Шаг 3: Пример кода Python (как и раньше)

```python
from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")

db = client["mydatabase"]
collection = db["mycollection"]

collection.insert_one({"name": "Mongo via Docker Compose!"})
print("OK")
```

## 🔐 Почему запрашивает логин/пароль?

Потому что `mongo-express` ожидает, что MongoDB использует **аутентификацию**. Если ты не включал авторизацию в MongoDB, то нужно:

1. Либо **отключить** в `mongo-express` проверку логина/пароля.
2. Либо **включить** авторизацию и указать логин/пароль в переменных окружения.

---

## ✅ Простое решение: отключить авторизацию (если MongoDB работает без неё)

Измени `mongo-express` часть в `docker-compose.yml` так:

```yaml
  mongo-express:
    image: mongo-express
    container_name: mongo-express
    ports:
      - "8081:8081"
    environment:
      - ME_CONFIG_MONGODB_SERVER=mongodb
      - ME_CONFIG_BASICAUTH_USERNAME=       # отключаем логин
      - ME_CONFIG_BASICAUTH_PASSWORD=       # и пароль
```

Если хочешь полностью убрать BasicAuth (вход без логина):
```yaml
      - ME_CONFIG_BASICAUTH=false
```

> **Важно:** если ты оставляешь это открытым в интернете — лучше всё-таки использовать логин/пароль.

---

## 🔐 Если хочешь включить авторизацию в MongoDB

1. Добавь пользователя в MongoDB (например, через `mongosh`):

```js
use admin
db.createUser({
  user: "admin",
  pwd: "password123",
  roles: [{ role: "root", db: "admin" }]
})
```

2. Перезапусти MongoDB с включенной авторизацией:

```yaml
  mongodb:
    image: mongo
    container_name: mongodb
    ports:
      - "27017:27017"
    environment:
      - MONGO_INITDB_ROOT_USERNAME=admin
      - MONGO_INITDB_ROOT_PASSWORD=password123
    volumes:
      - mongodb_data:/data/db
```

3. Добавь эти же данные в `mongo-express`:

```yaml
  mongo-express:
    image: mongo-express
    container_name: mongo-express
    ports:
      - "8081:8081"
    environment:
      - ME_CONFIG_MONGODB_SERVER=mongodb
      - ME_CONFIG_MONGODB_ADMINUSERNAME=admin
      - ME_CONFIG_MONGODB_ADMINPASSWORD=password123
      - ME_CONFIG_BASICAUTH_USERNAME=admin
      - ME_CONFIG_BASICAUTH_PASSWORD=password123
```

## 🔁 Как перезапустить контейнер с изменениями

### 📌 Шаг 1: Останови текущие контейнеры

В каталоге, где находится `docker-compose.yml`, выполни:

```bash
docker-compose down
```

> 🔥 **Если ты хочешь сбросить всё включая данные (например, удалить базу):**
```bash
docker-compose down -v
```
⚠️ `-v` удаляет все volumes (и значит, твоя Mongo-база тоже исчезнет).

---

### 📌 Шаг 2: Убедись, что ты сохранил `docker-compose.yml` с нужными переменными окружения

Для MongoDB с аутентификацией:
```yaml
    environment:
      - MONGO_INITDB_ROOT_USERNAME=admin
      - MONGO_INITDB_ROOT_PASSWORD=password123
```

И для Mongo Express:
```yaml
    environment:
      - ME_CONFIG_MONGODB_ADMINUSERNAME=admin
      - ME_CONFIG_MONGODB_ADMINPASSWORD=password123
      - ME_CONFIG_BASICAUTH_USERNAME=admin
      - ME_CONFIG_BASICAUTH_PASSWORD=password123
```

---

### 📌 Шаг 3: Запусти снова

```bash
docker-compose up -d
```

---

### 📌 Шаг 4: Убедись, что всё работает

Проверь в браузере:
- Mongo Express: [http://localhost:8081](http://localhost:8081) http://localhost:8081/
- Он должен запросить логин/пароль (`admin` / `password123`)

Либо из Python:

```python
from pymongo import MongoClient

client = MongoClient("mongodb://admin:password123@localhost:27017/")
db = client["test"]
print(db.list_collection_names())
```
Да, это ожидаемое поведение — и я объясню, почему ты **не видишь данных в `/data/db` после `docker-compose down`**, даже если ты не удалял volume (`-v` не использовал).

---

## 🧠 Ключевой момент: `/data/db` — внутри контейнера

Если ты не настраивал **bind-монтирование на хост**, то все данные хранятся в **Docker volume**, а не в папке твоей файловой системы.

### 🔍 То есть:
```yaml
volumes:
  - mongodb_data:/data/db
```

→ это **Docker-managed volume**, он не отображается как обычная папка в проекте.

---

## 🔎 Как посмотреть содержимое volume

Ты не найдешь его в проектной папке как `/data/db`, но можешь:

### 1. Посмотреть список томов:
```bash
docker volume ls
```

### 2. Найти путь к физическому хранилищу:
```bash
docker volume inspect mongodb_data
```

В выводе будет что-то вроде:
```json
"Mountpoint": "/var/lib/docker/volumes/mongodb_data/_data"
```

> На Windows с WSL2 путь будет внутри Linux-среды Docker.

---

## ✅ Как сделать, чтобы данные сохранялись **в видимую папку**

Если хочешь, чтобы MongoDB писала данные прямо в папку проекта (и ты мог видеть файлы), нужно использовать **bind-монтаж** вместо volume:

### 🔁 Измени volume на bind-mount:

```yaml
mongodb:
  image: mongo
  container_name: mongodb
  ports:
    - "27017:27017"
  environment:
    - MONGO_INITDB_ROOT_USERNAME=admin
    - MONGO_INITDB_ROOT_PASSWORD=password123
  volumes:
    - ./mongo-data:/data/db  # <--- вот здесь
```

Теперь Mongo будет писать данные в папку `./mongo-data`, и ты увидишь там файлы после запуска.

---

## ❗ Важно: bind-монтаж может вызвать ошибки прав на Windows

Если вдруг Mongo не сможет писать в `./mongo-data`, ты можешь:
- Убедиться, что папка существует и не защищена системой.
- Запустить Docker в режиме WSL2.
- Или остаться на volumes, если всё работает.

Вот **шпаргалка по работе с MongoDB из Python** с помощью самой популярной библиотеки [`pymongo`](https://pymongo.readthedocs.io/en/stable/) — всё в формате markdown:

---

# Python & MongoDB (pymongo): Основные команды

## 1. **Установка pymongo**

```bash
pip install pymongo
```

---

## 2. **Подключение к базе**

```python
from pymongo import MongoClient

# Пример подключения (localhost, стандартный порт, логин/пароль)
client = MongoClient("mongodb://root:example@localhost:27017/")

# Выбор базы и коллекции
db = client["testdb"]             # имя базы данных
coll = db["users"]                # имя коллекции
```

---

## 3. **Вставка документов**

```python
# Вставить один документ
coll.insert_one({"name": "Alice", "age": 27})

# Вставить много документов
coll.insert_many([
    {"name": "Bob", "age": 30},
    {"name": "Carol", "age": 22}
])
```

---

## 4. **Поиск документов**

```python
# Найти один документ
user = coll.find_one({"name": "Alice"})
print(user)

# Найти все документы
for doc in coll.find():
    print(doc)

# Фильтр с условиями
for doc in coll.find({"age": {"$gte": 25}}):
    print(doc)
```

---

## 5. **Обновление документов**

```python
# Обновить один документ
coll.update_one({"name": "Alice"}, {"$set": {"age": 28}})

# Обновить несколько документов
coll.update_many({"age": {"$lt": 25}}, {"$set": {"status": "young"}})
```

---

## 6. **Удаление документов**

```python
# Удалить один документ
coll.delete_one({"name": "Bob"})

# Удалить несколько документов
coll.delete_many({"age": {"$gte": 30}})
```

---

## 7. **Создание индекса**

```python
# По полю name (по возрастанию)
coll.create_index("name")
```

---

## 8. **Подсчет количества документов**

```python
count = coll.count_documents({})
print("Всего документов:", count)
```

---

## 9. **Агрегация**

```python
# Группировка и подсчет среднего возраста
pipeline = [
    {"$group": {"_id": None, "avg_age": {"$avg": "$age"}}}
]
for row in coll.aggregate(pipeline):
    print(row)
```

---

## 10. **Работа с ObjectId**

```python
from bson.objectid import ObjectId

doc = coll.find_one()
id = doc["_id"]
doc2 = coll.find_one({"_id": ObjectId(str(id))})
```

---

## 11. **Закрытие соединения**

```python
client.close()
```

---

## 12. **Частые проблемы**

* Проверь порт/логин/пароль и uri подключения (`mongodb://root:example@localhost:27017/`).
* В docker-compose для кода используй имя контейнера (`mongo`), если питон-контейнер и mongo запускаются вместе.
* ObjectId всегда нужен при поиске по `_id`.

---

## 13. **Пример работы с вложенными структурами**

```python
coll.insert_one({"user": {"name": "Eva", "address": {"city": "London"}}})

for doc in coll.find({"user.address.city": "London"}):
    print(doc)
```

---

## 14. **Удалить все документы в коллекции**

```python
coll.delete_many({})
```

---

## 15. **Список баз и коллекций**

```python
print(client.list_database_names())
print(db.list_collection_names())
```

---

**Полная документация:**

* [https://pymongo.readthedocs.io/en/stable/](https://pymongo.readthedocs.io/en/stable/)

---

**Если нужны примеры под твой формат данных — скидывай структуру, подправлю под задачу!**
