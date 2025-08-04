from llama_cpp import Llama
from analysis_functions.primary_disease_identifier import identify_primary_disease
from analysis_functions.disease_tracking import track_disease_context
from analysis_functions.new_disease_splitter import split_on_new_disease
from analysis_functions.text_summarizing import summarize_text


if __name__ == "__main__":
    import os
    from pprint import pprint
    from core.utils import custom_print
    from chunking import PageChunkIndexer

    MODELS_DIR = r"C:/Users/Dream Machines/.lmstudio/models"
    LLAMA_MODEL_PATH = os.path.join(MODELS_DIR, r"QuantFactory/Llama3-Med42-8B-GGUF/Llama3-Med42-8B.Q3_K_S.gguf")
    INDEX_PATH = "./faiss_db/paeds_full"

    PAGES = [89, 90, 91, 92, 93]

    indexer = PageChunkIndexer(faiss_index_path=INDEX_PATH)
    llm = Llama(
        model_path=LLAMA_MODEL_PATH,
        n_ctx=8192,  # 8192 4096
        n_threads=8,
        n_gpu_layers=1,
        # seed=42,
        # temperature=0.1,  # ✅ отключает стохастичность
        # top_p=1.0,  # ✅ не ограничивает выбор токенов
        verbose=False
    )

    print(f"\n📄 Все чанки со страниц {PAGES}")
    previous_disease = "absent disease"
    summaries = []
    for meta in indexer.filter_by_pages(PAGES):
        llm.reset()

        page_number = meta['page']
        text = meta['text']
        print(f"\nPage: {page_number}...")
        print("-" * 160)
        pprint(text, width=160)
        print("-" * 160)
        # results = extract_diseases_from_text(text, LLAMA_MODEL_PATH)
        # for disease in results:
        #     if "error" in disease:
        #         print(f"Error: {disease['error']}")
        #         print("repaired_json:")
        #         pprint(disease["repaired_json"], width=160)
        #         print("raw:")
        #         pprint(disease["raw"], width=160)
        #     else:
        #         print(disease)

        identifier_results = identify_primary_disease(text, llm)
        custom_print("primary_disease_identifier", identifier_results, width=160)
        print(f"{previous_disease=}")

        splitter_result = split_on_new_disease(text, llm)
        custom_print("new_disease_splitter", splitter_result, width=160)

        summary = summarize_text(text, llm)
        prev_context = summaries[-2:] if len(summaries) >= 2 else summaries
        custom_print("summarized text:", summary, width=160)

        tracking_results = track_disease_context(text, previous_disease, llm, previous_summaries=prev_context)
        summaries.append(summary)
        custom_print("disease_tracking", tracking_results, width=160, is_line=False)
        if "error" not in identifier_results:
            previous_disease = identifier_results["disease"]
            print(f"new previous_disease={previous_disease}")
        print("="*160)


