from johnsnowlabs import nlp, medical

# Инициализация Spark (один раз в проекте)
nlp.install()   # Только один раз
nlp.start()     # Старт сессии

# Загрузка пайплайна
pipeline = medical.PipelineModel.from_pretrained("mesh_umls_resolver", "en", "clinical/models")

# Пример запроса
result = pipeline.annotate("The patient is experiencing dyspnea and bronchiolitis.")
print(result["umls_chunk"])
