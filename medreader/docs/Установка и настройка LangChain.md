
# 🚀 **Установка и настройка LangChain (актуально на 2025 год)**

---

## 1️⃣ **Создайте виртуальную среду (рекомендуется)**

```bash
python -m venv llm_env
# Windows:
llm_env\Scripts\activate
# Linux/Mac:
source llm_env/bin/activate
```

---

## 2️⃣ **Установите необходимые модули**

В 2024–2025 году LangChain разделён на несколько пакетов:

- **langchain-core** — ядро
    
- **langchain-community** — поддержка community-интеграций
    
- **langchain-openai** — поддержка OpenAI API и совместимых серверов (включая LM Studio, Ollama и др.)
    
- **langchain-huggingface** — поддержка HuggingFace
    
- - опциональные: langchain-anthropic, langchain-google и др.
        

### **Базовая установка для OpenAI/LM Studio/совместимых:**

```bash
pip install -U langchain-core langchain-openai langchain-community
```

### **Если нужны HuggingFace-пайплайны:**

```bash
pip install -U langchain-huggingface
```

### **Для локальных моделей:**

```bash
pip install -U transformers accelerate
```

---

## 3️⃣ **Проверьте версии (не обязательно, но полезно):**

```bash
pip show langchain-core langchain-openai langchain-community
```

---

## 4️⃣ **Пример кода для проверки установки (OpenAI или LM Studio):**

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

llm = ChatOpenAI(
    openai_api_base="http://localhost:1234/v1",  # LM Studio или другой OpenAI-совместимый сервер
    openai_api_key="not-needed-for-lm-studio",   # любое значение
    model_name="Llama3-Med42-8B",                # имя вашей модели
    temperature=0.0
)

