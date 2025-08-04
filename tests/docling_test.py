"""
pip install docling
"""
from docling.document_converter import DocumentConverter

source = r"D:\PycharmMedProjects\MedReader\data\books\en_ext\Easy Paediatrics.pdf"  # Или URL, например, "https://arxiv.org/pdf/2408.09869"
converter = DocumentConverter()
result = converter.convert(source)
print(result.document.export_to_markdown())  # Выводит Markdown