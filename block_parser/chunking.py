import os
from typing import List, Dict
import fitz
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from tqdm import tqdm


class PageChunkIndexer:
    def __init__(self, faiss_index_path: str = None, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.metadata = []
        self.chunks = []
        self.index_path = faiss_index_path
        self.max_words = 512

        if faiss_index_path and self._check_index_files(faiss_index_path):
            print(f"📦 Loading FAISS index from: {faiss_index_path}")
            self.load_faiss_index(faiss_index_path)

    def process_pages_to_faiss(self,
                               pdf_paths: List[str], faiss_index_path: str = None,
                               start_page: int = None, end_page: int = None, debug: bool = False):
        all_chunks = []
        all_metadata = []

        for pdf_path in pdf_paths:
            print(f"\n📘 Processing file: {pdf_path}")
            doc = fitz.open(pdf_path)

            _start = start_page if start_page is not None else 0
            _end = end_page if end_page is not None else len(doc) - 1

            for page_num in tqdm(range(_start, _end + 1), ncols=50, desc="Pages"):
                text = self.extract_text_from_page(doc, page_num)
                chunks = self.chunk_text(text)

                if debug:
                    print(f"\n🔍 Page {page_num + 1} — {len(chunks)} chunks")
                    for i, ch in enumerate(chunks[:3]):
                        print(f"Chunk {i}: {ch[:150]}...\n")

                all_chunks.extend(chunks)
                all_metadata.extend([{
                    "page": page_num + 1,
                    "chunk_num": i,
                    "source": os.path.basename(pdf_path)
                } for i in range(len(chunks))])

        self._save_chunks_to_faiss(all_chunks, all_metadata, faiss_index_path or self.index_path)

    def _save_chunks_to_faiss(self, chunks: List[str], metadata: List[Dict], faiss_index_path: str):
        embeddings = self.model.encode(chunks, show_progress_bar=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)

        os.makedirs(os.path.dirname(faiss_index_path), exist_ok=True)
        faiss.write_index(index, faiss_index_path + ".index")
        np.save(faiss_index_path + "_metadata.npy", metadata)
        np.save(faiss_index_path + "_chunks.npy", chunks)

        self.index = index
        self.metadata = metadata
        self.chunks = chunks

        print(f"✅ Saved {len(chunks)} chunks to {faiss_index_path}")

    def load_faiss_index(self, index_path: str):
        self.index = faiss.read_index(index_path + ".index")
        self.metadata = np.load(index_path + "_metadata.npy", allow_pickle=True).tolist()
        self.chunks = np.load(index_path + "_chunks.npy", allow_pickle=True).tolist()

    def search(self, query: str, top_k: int = 5):
        if self.index is None:
            raise ValueError("FAISS index not loaded.")
        query_vec = self.model.encode([query])
        num_chunks = len(self.chunks)

        if top_k > num_chunks:
            print(f"⚠️ Requested top_k={top_k}, but only {num_chunks} chunks available. Adjusting top_k.")
            top_k = num_chunks

        if np.any(np.isnan(query_vec)) or np.any(np.isinf(query_vec)):
            print("Error: Query vector contains NaN or inf")

        distances, indices = self.index.search(query_vec, top_k)

        print(f"🔍 Query vector norm: {np.linalg.norm(query_vec):.2f}")
        print(f"🔎 FAISS indices: {indices}")
        print(f"📐 FAISS distances: {distances}")

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.metadata):
                results.append({
                    **self.metadata[idx],
                    "score": float(distances[0][i]),
                    "text": self.chunks[idx]
                })
        return results

    def filter_by_pages(self, pages: List[int]) -> List[Dict]:
        matched = []
        for meta, chunk in zip(self.metadata, self.chunks):
            if meta['page'] in pages:
                matched.append({**meta, "text": chunk})
        return matched

    @staticmethod
    def _check_index_files(base_path: str) -> bool:
        return all([
            os.path.exists(base_path + ".index"),
            os.path.exists(base_path + "_metadata.npy"),
            os.path.exists(base_path + "_chunks.npy")
        ])

    def chunk_text(self, text: str) -> List[str]:
        words = text.split()
        return [" ".join(words[i:i + self.max_words]) for i in range(0, len(words), self.max_words)]

    @staticmethod
    def extract_text_from_page(doc, page_num: int) -> str:
        page = doc.load_page(page_num)
        return page.get_text("text")


if __name__ == "__main__":
    from pprint import pprint

    BOOK_DIR = r"../data/books/en_ext"
    FILES = ["Easy Paediatrics.pdf"]
    PDF_PATHS = [os.path.join(BOOK_DIR, f) for f in FILES]
    INDEX_PATH = "./faiss_db/paeds_full"

    indexer = PageChunkIndexer(faiss_index_path=INDEX_PATH)

    if indexer.index is None:
        indexer.process_pages_to_faiss(PDF_PATHS, faiss_index_path=INDEX_PATH, start_page=70, end_page=120, debug=True)

    print("\n📥 Поиск")
    res = indexer.search("TYPICAL SIGNS OF MENINGITIS")
    for r in res:
        pprint(r)

    print("\n📄 Все чанки со страниц 90 и 91")
    for meta in indexer.filter_by_pages([89, 90, 91]):
        pprint(meta)



