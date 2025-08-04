from llama_index.core import download_loader
from pathlib import Path

# Загрузка UnstructuredReader из LlamaIndex
UnstructuredReader = download_loader("UnstructuredReader")

# Инициализация ридера с настройками
loader = UnstructuredReader()

# Загрузка документа PDF
pdf_path = r"D:\PycharmMedProjects\MedReader\data\books\en_ext\Easy Paediatrics.pdf"
documents = loader.load_data(file=Path("example.pdf"), split_documents=False)

# Конвертация в Markdown
markdown_content = documents[0].get_content()

# Сохранение Markdown в файл
Path("output.md").write_text(markdown_content, encoding='utf-8')

print("Файл успешно сохранён как output.md")
