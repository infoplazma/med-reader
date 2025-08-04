from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")

db = client["mydatabase"]
collection = db["mycollection"]

# Поиск документа
doc = collection.find_one({"surname": "Mongo"})
if doc:
    print("✅ Документ найден:", doc)
else:
    collection.insert_one({"name": "Mongo via Docker Compose!", "surname": "Mongo"})
print("OK")
