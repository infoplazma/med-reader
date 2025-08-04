Конечно! Вот **шпаргалка по основным командам Docker для работы с MongoDB** и удобными админками (Mongo Express, MongoDB Compass), в формате markdown:

---

# Docker и MongoDB: Основные команды

## 1. **Быстрый старт MongoDB**

```bash
# Запуск MongoDB (локально, данные сохраняются в ./mongo-data)
docker run -d --name my-mongo \
  -p 27017:27017 \
  -v ./mongo-data:/data/db \
  -e MONGO_INITDB_ROOT_USERNAME=root \
  -e MONGO_INITDB_ROOT_PASSWORD=example \
  mongo:7
```

* **my-mongo** — имя контейнера
* **27017:27017** — внешний порт:внутренний порт
* **root/example** — логин/пароль администратора

---

## 2. **Управление контейнером**

```bash
# Остановить контейнер
docker stop my-mongo

# Запустить снова
docker start my-mongo

# Удалить контейнер (данные сохранятся на диске)
docker rm my-mongo
```

---

## 3. **Mongo Express — удобная web-админка**

```bash
docker run -d --name mongo-express \
  --link my-mongo:mongo \
  -p 8081:8081 \
  -e ME_CONFIG_MONGODB_ADMINUSERNAME=root \
  -e ME_CONFIG_MONGODB_ADMINPASSWORD=example \
  -e ME_CONFIG_MONGODB_SERVER=mongo \
  mongo-express
```

* **Mongo Express** будет доступен на [http://localhost:8081](http://localhost:8081)
* Логин/пароль — те же, что и у MongoDB

---

## 4. **Открыть интерактивный shell mongo внутри контейнера**

```bash
docker exec -it my-mongo mongosh -u root -p example
```

---

## 5. **Подключиться к MongoDB из своего кода**

* URI для подключения:
  `mongodb://root:example@localhost:27017/`

---

## 6. **MongoDB Compass — десктопная GUI-админка (рекомендуется!)**

1. [Скачать Compass](https://www.mongodb.com/try/download/compass)
2. Подключиться по URI выше (mongodb://root\:example\@localhost:27017/)

---

## 7. **Удалить все контейнеры и тома (ОСТОРОЖНО!)**

```bash
# Удалить все остановленные контейнеры
docker container prune

# Удалить все тома (все данные!)
docker volume prune
```

---

## 8. **Полезные Docker команды**

```bash
# Показать все контейнеры
docker ps -a

# Посмотреть логи MongoDB
docker logs my-mongo

# Запустить mongo shell
docker exec -it my-mongo mongosh
```

---

## 9. **Быстрый compose-файл для Mongo + Mongo Express**

```yaml
# docker-compose.yml
version: '3'
services:
  mongo:
    image: mongo:7
    restart: always
    ports:
      - 27017:27017
    environment:
      MONGO_INITDB_ROOT_USERNAME: root
      MONGO_INITDB_ROOT_PASSWORD: example
    volumes:
      - ./mongo-data:/data/db

  mongo-express:
    image: mongo-express
    restart: always
    ports:
      - 8081:8081
    environment:
      ME_CONFIG_MONGODB_ADMINUSERNAME: root
      ME_CONFIG_MONGODB_ADMINPASSWORD: example
      ME_CONFIG_MONGODB_SERVER: mongo
```

```bash
docker compose up -d
```

---

## 10. **Частые проблемы**

* Если MongoDB не запускается, попробуй удалить старые данные в ./mongo-data (или поменяй имя тома).
* Если не работает Mongo Express — проверь пароль и имя контейнера в переменных окружения.
* Для внешнего доступа из другой машины: используй ip-хоста (или пробрось порт 27017).

---

**👨‍💻 Эту страничку можно держать как README.md в проекте! Если нужно — могу расширить под твой стек/случай.**

---
