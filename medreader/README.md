# medreader project

**Комментарии для документации:**

- `main.py` — Главная точка входа (CLI, web, agent pipeline)
- `config/settings.yaml` — Конфиг, параметры моделей, ключи, агенты
- `data/` — Исходные и импортные данные, проекты
- `models/vector_chunk_index.py` — Работа с FAISS, MongoDB, эмбеддингами
- `toolkit/` — Инструменты и шаблоны промптов
- `agents/` — Разные типы агентов
- `orchestration/` — Главный workflow и reasoning trace
- `utils/` — Вспомогательные функции
- `tests/` — Тесты
- `requirements.txt`, `README.md`, `.gitignore` — Служебные файлы

---

**Структура проекта:**
```markdown
medreader/
├── main.py
├── config/
│   └── settings.yaml
├── data/
│   ├── chunks.json
│   ├── diagnoses_data.json            # Итоговый файл с диагностической структурой
│   ├── projects/
├── models/
│   └── vector_chunk_index.py
├── toolkit/
│   ├── agentic_toolkit.py
│   ├── prompt_templates/
│   │   ├── search_prompt.jinja2
│   │   ├── summary_prompt.jinja2
│   │   ├── validation_prompt.jinja2
│   │   ├── extraction_symptoms.jinja2
│   │   ├── extraction_diagnosis_code.jinja2
│   │   ├── extraction_treatment.jinja2
│   │   ├── extraction_medications.jinja2
│   │   ├── extraction_category.jinja2
│   │   ├── extraction_incidence.jinja2
│   │   ├── extraction_prevalence.jinja2
│   │   ├── extraction_rules.jinja2
│   │   ├── extraction_redflag.jinja2
│   │   ├── extraction_causes.jinja2
│   │   ├── extraction_when_to_seek.jinja2
│   │   ├── extraction_disclaimer.jinja2
│   │   └── project_planner.jinja2
├── agents/
│   ├── __init__.py
│   ├── base_agent.py                    # Базовый класс всех агентов
│   ├── retrieval_router_agent.py        # 1. Агент выбора релевантных разделов источников
│   ├── context_collector_agent.py       # 2. Агент сбора текста чанков по headers/source
│   ├── diagnosis_code_agent.py          # 3. Извлекает diagnosis_code (МКБ10)
│   ├── diagnosis_description_agent.py   # 4. Извлекает diagnosis_description (название)
│   ├── symptoms_agent.py                # 5. Извлекает accompanying_symptoms (+explanation, weight, order)
│   ├── causes_agent.py                  # 6. Извлекает possible_causes
│   ├── treatment_agent.py               # 7. Извлекает general_treatment_recommendations
│   ├── medications_agent.py             # 8. Извлекает recommended_medications
│   ├── category_agent.py                # 9. Извлекает category (из WHO/MKB)
│   ├── incidence_agent.py               # 10. Извлекает estimated_incidence_per_million
│   ├── prevalence_agent.py              # 11. Извлекает prevalence_rate
│   ├── when_to_seek_agent.py            # 12. Извлекает when_to_seek_medical_attention
│   ├── redflag_agent.py                 # 13. Извлекает red_flag (опасные признаки)
│   ├── rules_agent.py                   # 14. Извлекает rules_determining_diagnosis
│   ├── disclaimer_agent.py              # 15. Извлекает disclaimer (отказ от ответственности)
│   ├── validation_agent.py              # 16. Валидатор структуры (валидация результата)
│   ├── structuring_agent.py             # 17. Формирует итоговую структуру diagnosis
│   ├── orchestrator_agent.py            # 18. Главный агент-оркестратор workflow (управляет всеми шагами)
├── orchestration/
│   ├── agentic_workflow.py
│   └── reasoning_trace.py
├── utils/
│   ├── chunk_utils.py
│   ├── mongo_serialization.py
│   ├── logger.py
│   ├── openai_utils.py
│   └── text_normalization.py           # Функции нормализации заголовков и текста для поиска
├── tests/
│   ├── test_vector_chunk_index.py
│   ├── test_agentic_toolkit.py
│   ├── test_agents/
│   │   ├── test_retrieval_router_agent.py
│   │   ├── test_context_collector_agent.py
│   │   ├── test_diagnosis_code_agent.py
│   │   ├── test_symptoms_agent.py
│   │   ├── test_validation_agent.py
│   │   └── ...
├── requirements.txt
├── README.md
└── .gitignore

```

Вот подробная **концепция agentic workflow** для **анализа медицинских источников** с дальнейшей подготовкой валидной обучающей структуры для классификаторов диагнозов (`diagnoses_data.json`). Вся система строится на **последовательной (или параллельной) работе агентов** разных типов: Extraction, Structuring, Validation, Orchestration.

---

## Общая схема и логика работы

### 1. Архитектура агентов

* **OrchestratorAgent** — управляет пайплайном, координирует вызовы подагентов, следит за состоянием данных, reasoning trace.
* **ExtractionAgents** — каждый отвечает за определенный тип информации (извлекает только факты из источника):

  * *DiagnosisCodeAgent*
  * *DiagnosisDescriptionAgent*
  * *IncidenceAgent*
  * *PrevalenceAgent*
  * *CategoryAgent*
  * *SymptomsAgent*
  * *CausesAgent*
  * *TreatmentAgent*
  * *MedicationsAgent*
  * *WhenToSeekAgent*
  * *RedFlagAgent*
  * *RulesAgent*
  * *DisclaimerAgent*
* **StructuringAgent** — агрегирует, объединяет и форматирует результат, формирует итоговую структуру.
* **ValidationAgents** — проверяют полноту, валидацию и "groundedness" по источнику (не додумывать!).
* **Feedback/TraceAgent** — собирает все reasoning traces, логи для explainability, аудита и отладки.

### 2. Этапы пайплайна (workflow)

1. **Инициализация:**
   Orchestrator получает список медицинских источников, их чанки, выбранные релевантные разделы (`relevant_headers`).
2. **Поочередный вызов ExtractionAgents:**
   Для каждого поля вызывается соответствующий агент, который ищет ТОЛЬКО в выделенных чанках релевантные фрагменты (без галлюцинаций, все должно быть процитировано из источника).
3. **Сбор результатов и валидация:**
   Валидационный агент проверяет заполненность, наличие противоречий, отсутствие "галлюцинаций", соответствие формата (например, поля из MK10, prevalence только если встречается в источнике и пр.).
4. **Агрегация и структурирование:**
   StructuringAgent собирает все в итоговую структуру (словарь) + при необходимости форматирует для json.
5. **Финальная валидация и экспорт:**
   Финальный agent проверяет, что структура соответствует schema, и записывает результат.

---

## Расписание агентов: кто за что отвечает

| Поле/Группа                           | Агент                     | Комментарий                              |
| ------------------------------------- | ------------------------- | ---------------------------------------- |
| `"source"`                            | SourceAgent               | Явно из чанка или метаданных             |
| `"diagnosis_code"`                    | DiagnosisCodeAgent        | Ищет MK10, ICD-10, "code"                |
| `"diagnosis_description"`             | DiagnosisDescriptionAgent | Явный диагноз или нозология              |
| `"estimated_incidence_per_million"`   | IncidenceAgent            | Только числа из WHO/источника            |
| `"prevalence_rate"`                   | PrevalenceAgent           | Аналогично                               |
| `"category"`                          | CategoryAgent             | Класс по классификации ВОЗ/МКБ           |
| `"accompanying_symptoms"`             | SymptomsAgent             | Парсит списки симптомов с весами и expl. |
| `"possible_causes"`                   | CausesAgent               | Перечень причин, если есть               |
| `"general_treatment_recommendations"` | TreatmentAgent            | Только что явно в тексте                 |
| `"recommended_medications"`           | MedicationsAgent          | И дозы, если есть, и кто может назначать |
| `"when_to_seek_medical_attention"`    | WhenToSeekAgent           | Только explicit из source                |
| `"red_flag"`                          | RedFlagAgent              | Срочные признаки (напр. красные флаги)   |
| `"rules_determining_diagnosis"`       | RulesAgent                | Алгоритмы, таблицы, сочетания признаков  |
| `"disclaimer"`                        | DisclaimerAgent           | Явный дисклеймер, если есть              |

**ValidationAgent** проверяет:

* заполнялись только найденным в тексте,
* все обязательные поля есть,
* все значения валидны по типу (например, prevalence — float/int),
* cross-check на противоречия.

**StructuringAgent**:

* формирует итоговый dict/JSON согласно schema, вызывает агентов, если что-то отсутствует.

---

## Как реализовать agentic workflow для сбора структуры

### 1. Оркестратор (`DiagnosisExtractionOrchestrator`)

* На вход: список источников, структурные и семантические чанки, соответствующие diagnosis.
* Для каждого diagnosis запускает цикл вызова extraction-агентов по списку.
* Результат каждого шага кладёт в trace (reasoning).
* После сбора всех полей — вызывает валидацию, затем форматирует и экспортирует результат.

#### Пример архитектуры:

```python
class DiagnosisExtractionOrchestrator(BaseAgent):
    def __init__(self, toolkit, llm):
        # ...
        self.agents = {
            "source": SourceAgent(toolkit, llm),
            "diagnosis_code": DiagnosisCodeAgent(toolkit, llm),
            "diagnosis_description": DiagnosisDescriptionAgent(toolkit, llm),
            # ... и так далее для каждого поля
        }
        self.validation_agent = ValidationAgent(toolkit, llm)
        self.structuring_agent = StructuringAgent()

    def run(self, relevant_chunks: List[Chunk], trace: ReasoningTrace) -> Dict:
        result = {}
        for field, agent in self.agents.items():
            value, agent_trace = agent.extract(relevant_chunks)
            result[field] = value
            trace.add_trace(field, agent_trace)
        # Validation
        is_valid, validation_trace = self.validation_agent.validate(result, relevant_chunks)
        trace.add_trace("validation", validation_trace)
        if not is_valid:
            # либо исправить, либо пометить флагом "needs_review"
            result["validation_errors"] = validation_trace
        return result
```

---

### 2. Примерный **pipeline** агентов

1. **RetrievalRouterAgent** — выбирает релевантные разделы/оглавления источника под задачу (уже реализован).
2. **ContextCollectorAgent** — достаёт текст чанков по этим разделам.
3. **DiagnosisExtractionOrchestrator** — для каждого диагноза:

   * вызывает extraction-агентов (одного за другим/параллельно),
   * складывает результат,
   * вызывает validation,
   * передаёт на structuring/export.
4. **ValidationAgent** — проверяет, что нет “галлюцинаций”, все поля есть, типы правильные, значения из источника.
5. **StructuringAgent** — собирает итоговую структуру согласно schema.

---

### 3. Как работают extraction-агенты

* Каждый агент получает: **список чанков** (от ContextCollectorAgent, по нужному header/section/source)
* Для каждого нужного поля ищет наиболее подходящий span/таблицу/значение (может использовать LLM function-calling, но только с контекстом чанков)
* **Не додумывает!** Если в источнике нет — ставит `null` или `""`, возможно, помечает поле `"not_found_in_source": true`

**Пример кода для SymptomsAgent:**

```python
class SymptomsAgent(BaseAgent):
    def extract(self, chunks: List[Chunk]) -> Tuple[List[Dict], List[str]]:
        # Можно: искать все списки, где встречается слово "symptoms" и вытаскивать их вместе с объяснением
        # ... или вызывать LLM с промптом типа: "Перечисли все симптомы, встречающиеся в этом тексте, строго процитируй из текста и приведи короткое объяснение."
        ...
```

---

### 4. Валидация (ValidationAgent)

* Проверяет, что все обязательные поля не пустые.
* Проверяет, что все поля заполнялись только из текста (можно сопоставить кусок поля с исходным чанк-текстом).
* Проверяет уникальность diagnosis\_code, соответствие формата MK10 и др.
* Проверяет веса симптомов, чтобы не выходили за пределы (0.0–1.0).
* Проверяет, что "rules" действительно на основе accompanying\_symptoms.

---

### 5. Трейсы и explainability

* Каждый agent добавляет reasoning шаги (почему и где нашёл нужное, если не нашёл — почему).
* Orchestrator агрегирует и сохраняет всё это в общий log/audit.

---

### 6. Итоговая структура

**diagnoses\_data.json**:

```json
{
  "fields_description": { ... },
  "diagnoses": [
    { ... (собранное поле, обязательно ссылка на источник и текст, при необходимости — на номер страницы/чанка) }
  ]
}
```

---

### 7. Обучение классификатора

* После сбора и валидации структуры (`diagnoses_data.json`) можно строить обучающую выборку:

  * Каждое заболевание — объект/пример
  * `"accompanying_symptoms"` — список признаков с весами, объяснением, используется как признаки для ML
  * `"rules_determining_diagnosis"` — формализуются в правила для rule-based/LLM-ассоциированного классификатора
  * `"recommended_medications"` и т.д. — могут служить таргетами для других задач (рекомендательные системы)
  * Признаки валидации и объяснений ("reason") можно использовать для data augmentation и объяснимости моделей

---

### 8. Модульная структура проекта (пример)

```
medreader/
  agents/
    base_agent.py
    orchestrator_agent.py
    context_collector_agent.py
    retrieval_router_agent.py
    validation_agent.py
    symptoms_agent.py
    diagnosis_code_agent.py
    ... (etc — для каждого extraction-поля)
  toolkit/
    agentic_toolkit.py
  models/
    vector_chunk_index.py
  data/
    chunks.json
    diagnoses_data.json
  orchestration/
    reasoning_trace.py
    workflow.py
  ...
```

---

## РЕЗЮМЕ

* **Каждое поле diagnoses\_data.json — responsibility отдельного extraction-агента**
* **Orchestrator управляет вызовом агентов, валидацией, сборкой структуры**
* **ValidationAgent** обязательно присутствует в конце пайплайна
* **Trace/Explainability** ведётся на каждом шаге
* **Никакой генерации фактов вне источника**
* Готовая структура → для обучения rule-based/ML/LLM-классификаторов диагнозов

---

