
## 🟢 **Как это реализовать (на примере RetrievalQA и ChunkedChain):**

### 1. **Создайте ваш chunked\_chain на основе выбранного llm и промпта**

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

llm = ChatOpenAI(
    openai_api_base="http://localhost:1234/v1",
    openai_api_key="not-needed-for-lm-studio",
    model_name="Llama3-Med42-8B",
    temperature=0.0,
)
prompt = ChatPromptTemplate.from_template("Name the symptoms of the disease: {text}")
chain = prompt | llm

from llama3_tokenizer_counter import Llama3TokenizerCounter
tokenizer_counter = Llama3TokenizerCounter("m42-health/Llama3-Med42-8B")

chunked_chain = ChunkedChain(
    chain=chain,
    tokenizer_counter=tokenizer_counter,
    input_max_tokens=1500,
    output_max_tokens=400,
    chunk_overlap_tokens=100,
    aggregate_prompt="Summarize the following answers:\n\n{answers}\n\nSummary:",
    chunk_key="text"
)
```

---

### 2. **Создайте RetrievalQA с кастомным “LLM”**

В RetrievalQA (и большинстве LangChain chain) можно передать вместо `llm` **любой вызываемый объект** (`Callable`), у которого есть метод `.invoke()` или `.run()`, возвращающий строку.

**Реализация:**

```python
from langchain.chains import RetrievalQA

class ChunkedChainWrapper:
    """
    Обёртка для использования chunked_chain в RetrievalQA, чтобы передавать user_question как {"text": ...}
    """
    def __init__(self, chunked_chain):
        self.chunked_chain = chunked_chain

    def __call__(self, prompt: str, **kwargs):
        # RetrievalQA передаёт prompt в виде строки (обычно это вопрос + найденный контекст)
        return self.chunked_chain.invoke({"text": prompt})

    def invoke(self, prompt: str, **kwargs):
        return self.__call__(prompt, **kwargs)

# Обернём chunked_chain
wrapped_llm = ChunkedChainWrapper(chunked_chain)
```

---

### 3. **Создаём RetrievalQA с вашим chunked\_chain:**

```python
qa_chain = RetrievalQA.from_chain_type(
    llm=wrapped_llm,
    retriever=retriever,
)
```

---

### 4. **Используем как обычно:**

```python
result = qa_chain.run("Вопрос пользователя?")
print(result)
```

---

## 📝 **Пояснения:**

* **RetrievalQA** получает пользовательский вопрос, расширяет его контекстом из retriever, подаёт на LLM (теперь — ваш chunked\_chain), который делит длинный контекст на чанки и агрегирует результат.
* Благодаря обёртке, ваша ChunkedChain подсовывается вместо обычного LLM.
* Вы можете кастомизировать aggregate\_prompt, шаблон prompt, лимиты токенов и прочее.

---

### **Если хотите поддерживать не только строки, но и dict (например, если Retriever возвращает dict с ключом "context" или "text") — доработайте **call** так:**

```python
def __call__(self, prompt: str, **kwargs):
    if isinstance(prompt, dict):
        return self.chunked_chain.invoke(prompt)
    else:
        return self.chunked_chain.invoke({"text": prompt})
```

---

## ✅ **Итог:**

* Заменить llm на chunked\_chain через обёртку — просто!
* Всё остальное в RetrievalQA работает так же, как и с обычным LLM.
* Таким образом, вся цепочка становится “устойчивой” к длинным контекстам.

---

Да, **этот же подход с ChunkedChain можно адаптировать и для агентов LangChain** (например, в связке с инструментами LlamaIndex/LlamaIndexTool).

### Кратко:

* Любой `llm`, который вы передаёте агенту LangChain, может быть **кастомным** (главное — чтобы он имел метод `__call__` или `invoke`).
* Ваш `ChunkedChainWrapper` (как показано в предыдущем ответе) подходит для такой замены — он будет обрабатывать длинные запросы/контексты, разбивать на чанки и агрегировать ответы.

---

## 🟢 **Пошагово, как использовать ChunkedChain с агентом и инструментами:**

### 1. **Всё, как раньше — создаёте index, query\_engine, tool\_config, index\_tool:**

```python
from llama_index import VectorStoreIndex
# ... index уже создан ...
query_engine = index.as_query_engine()

from llama_index.langchain_helpers.agents import IndexToolConfig, LlamaIndexTool
tool_config = IndexToolConfig(
    query_engine=query_engine, 
    name="KnowledgeBase", 
    description="ищет информацию по внутренней базе знаний"
)
index_tool = LlamaIndexTool.from_tool_config(tool_config)
```

---

### 2. **Создаёте свой chunked\_chain и обёртку:**

```python
# (Этот кусок — как раньше)
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from llama3_tokenizer_counter import Llama3TokenizerCounter

llm = ChatOpenAI(
    openai_api_base="http://localhost:1234/v1",
    openai_api_key="not-needed-for-lm-studio",
    model_name="Llama3-Med42-8B",
    temperature=0.0,
)
prompt = ChatPromptTemplate.from_template("Name the symptoms of the disease: {text}")
chain = prompt | llm

tokenizer_counter = Llama3TokenizerCounter("m42-health/Llama3-Med42-8B")

chunked_chain = ChunkedChain(
    chain=chain,
    tokenizer_counter=tokenizer_counter,
    input_max_tokens=1500,
    output_max_tokens=400,
    chunk_overlap_tokens=100,
    aggregate_prompt="Summarize the following answers:\n\n{answers}\n\nSummary:",
    chunk_key="text"
)

class ChunkedChainWrapper:
    def __init__(self, chunked_chain):
        self.chunked_chain = chunked_chain

    def __call__(self, prompt, **kwargs):
        if isinstance(prompt, dict):
            return self.chunked_chain.invoke(prompt)
        return self.chunked_chain.invoke({"text": prompt})

    def invoke(self, prompt, **kwargs):
        return self.__call__(prompt, **kwargs)

# Создаём обёрнутый LLM
wrapped_llm = ChunkedChainWrapper(chunked_chain)
```

---

### 3. **Передаёте wrapped\_llm в initialize\_agent:**

```python
from langchain.agents import initialize_agent, AgentType

agent = initialize_agent(
    tools=[index_tool], 
    llm=wrapped_llm, 
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, 
    verbose=True
)
```

---

### 4. **Всё остальное — как обычно!**

```python
agent.run("Мой запрос, требующий использования базы знаний")
```

* Если на каком-то этапе агент или инструмент передаст длинный контекст в LLM,
  ваш chunked\_chain автоматически обработает его по правилам chunking и reduce.

---

## 📝 **Кратко:**

* `ChunkedChainWrapper` полностью совместим как “llm” с LangChain-агентом и инструментами.
* Такой подход даёт “иммунитет” к ошибкам длинных контекстов во всех связках LangChain/LlamaIndex/HuggingFace/LM Studio.

