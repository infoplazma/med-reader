from core.utils import pretty_print_json
from medreader.toolkit.agentic_toolkit import AgenticToolkit


def test_agentic_chunk_toolkit(toolkit: AgenticToolkit):
    """
    Базовый интеграционный тест для AgenticChunkToolkit.
    По мере добавления новых методов — расширяй этот тест.
    """
    print("="*60)
    print("1. Тестируем retrieve_chunks (semantic и metadata)...")
    semantic_results = toolkit.retrieve_chunks(query="Metabolism – principal site of synthesis", top_k=2)
    print(f"Semantic search returned {len(semantic_results)} results")
    for ch in semantic_results:
        print(ch.get('header'), ch.get('text')[:80], "...\n")

    if semantic_results:
        print("2. Тестируем compress_chunks (summary)...")
        def fake_summary(text): return "SUMMARY: " + text[:100]
        summary_chunk = toolkit.compress_chunks(semantic_results, summary_fn=fake_summary)
        print("Summary chunk:", summary_chunk['text'])

        print("3. Тестируем link_chunks (knowledge graph)...")
        G = toolkit.link_chunks(semantic_results)
        print(f"Graph nodes: {G.nodes()}, edges: {G.edges()}")

        print("4. Тестируем audit_chunk и get_chunk_history...")
        toolkit.audit_chunk(semantic_results[0], agent_id="test_agent")
        history = toolkit.get_chunk_history(semantic_results[0])
        print("History:", history)

        print("5. Тестируем annotate_chunk...")
        toolkit.annotate_chunk(semantic_results[0], tags=["test_tag"], notes="This is a test annotation.")
        print("Annotated chunk metadata:", semantic_results[0]['metadata'])

    print("6. Тестируем deduplicate_chunks...")
    deduped = toolkit.deduplicate_chunks(semantic_results + semantic_results)  # искусственно дублируем
    print(f"After deduplication: {len(deduped)} unique chunks")

    if semantic_results:
        print("7. Тестируем merge_chunks...")
        merged = toolkit.merge_chunks(semantic_results)
        print("Merged chunk text (start):", merged['text'][:100])

        print("8. Тестируем split_chunk...")
        splits = toolkit.split_chunk(merged, max_length=50)
        print(f"Splitted chunk into {len(splits)} parts, first part: {splits[0]['text'][:60]}")

    print("9. Тестируем build_llm_prompt...")
    prompt = toolkit.build_llm_prompt(semantic_results, max_tokens=100)
    print("Prompt for LLM:\n", prompt[:150])

    print("10. Тестируем экспорт/импорт чанков в файл...")
    toolkit.export_chunks("../../pdf2graph/chunks/test_chunks_export.json", semantic_results)
    imported = toolkit.import_chunks("../../pdf2graph/chunks/test_chunks_export.json")
    print(f"Imported {len(imported)} chunks from file.")

    print("11. Тестируем orchestrate_retrieval...")
    context_chunks = toolkit.orchestrate_retrieval("nutritional deficiencies", context_tokens=300)
    print(f"Orchestrator returned {len(context_chunks)} chunks.")

    print("12. Тестируем get_source_list_with_custom_contents...")
    sources = toolkit.get_sources_with_headers_text()
    pretty_print_json(sources)

    print("="*60)
    print("Все тесты прошли (расширяй по мере добавления методов!)")


if __name__ == "__main__":
    import os
    from medreader.models.vector_chunk_index import VectorChunkIndex

    # === ПУТИ К ФАЙЛАМ ===
    DATA_DIR = "../data"
    # === БАЗЫ ДАННЫХ ===
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"

    # Инициализация index и toolkit
    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)

    toolkit = AgenticToolkit(index)
    test_agentic_chunk_toolkit(toolkit)
