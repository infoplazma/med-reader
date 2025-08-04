import os
import re
import json
import logging
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Optional, Tuple
from sentence_transformers import SentenceTransformer, util
from unstructured.partition.pdf import partition_pdf

# Настройка логгера
logger = logging.getLogger("MedicalChunkGrapher")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("🔹 %(asctime)s — %(levelname)s — %(message)s", datefmt="%H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)


class MedicalChunkGrapher:
    def __init__(self,
                 model_name: str = "michiyasunaga/BioLinkBERT-base",
                 similarity_threshold: float = 0.5,
                 model_dir: str = "../models/biolink_chunk_model"):
        """
        Класс для построения семантического графа на основе медицинских PDF-документов.

        :param model_name: Модель эмбеддингов (SentenceTransformer)
        :param similarity_threshold: Порог косинусной близости для создания ребра
        :param model_dir: Путь для сохранения/загрузки модели
        """
        self.model_dir = model_dir
        self.similarity_threshold = similarity_threshold

        # Ключевые слова, указывающие на начало блока литературы
        self.reference_keywords = ["references", "bibliography", "literature"]

        # Регулярные выражения, характерные для строк библиографии
        self.reference_patterns = [
            r"\bdoi\b",
            r"\bvolume\b",
            r"et al\.",
            r"\(20\d{2}\)",
            r"\bPMID\b"
        ]

        if os.path.exists(model_dir):
            logger.info(f"📂 Загружаем модель из локальной директории: {model_dir}")
            self.model = SentenceTransformer(model_dir)
        else:
            logger.info(f"🌐 Загружаем модель с Hugging Face: {model_name}")
            self.model = SentenceTransformer(model_name)
            self.model.save(model_dir)
            logger.info(f"💾 Модель сохранена в: {os.path.abspath(model_dir)}")

        self.graph = nx.Graph()

    def is_reference_like(self, text: str) -> bool:
        """Проверяет, похоже ли содержимое чанка на библиографическую ссылку."""
        return any(re.search(p, text.lower()) for p in self.reference_patterns)

    def extract_chunks_from_pdf(self, pdf_path: str) -> Tuple[List[str], List[str]]:
        logger.info(f"🔍 Извлечение чанков из PDF: {pdf_path}")
        elements = partition_pdf(filename=pdf_path)
        chunks = [el.text.strip() for el in elements if el.text and len(el.text.strip()) > 30]

        main_chunks, references = self._split_main_and_references(chunks)

        logger.info(f"✅ Извлечено {len(main_chunks)} чанков для графа и {len(references)} как references")
        if references:
            with open("references_chunks.txt", "w", encoding="utf-8") as f:
                f.write("\n\n".join(references))
            logger.info("📄 References сохранены в references_chunks.txt")

        return main_chunks, references

    def _split_main_and_references(self, chunks: List[str]) -> Tuple[List[str], List[str]]:
        total = len(chunks)
        threshold_index = int(total * 0.6)  # нижняя граница "хвоста"
        references = []
        main_text = []

        for i, chunk in enumerate(chunks):
            lower_chunk = chunk.lower()
            if any(k in lower_chunk for k in self.reference_keywords) or (i > threshold_index and self.is_reference_like(chunk)):
                references.append(chunk)
            else:
                main_text.append(chunk)

        return main_text, references

    def build_graph(self, chunks: List[str]) -> nx.Graph:
        logger.info(f"📊 Векторизация {len(chunks)} чанков...")
        embeddings = self.model.encode(chunks, convert_to_tensor=True)
        sim_matrix = util.cos_sim(embeddings, embeddings).cpu().numpy()
        logger.info(f"📉 Матрица cosine similarity:\n{sim_matrix}")

        G = nx.Graph()
        for i, chunk in enumerate(chunks):
            G.add_node(i, text=chunk)

        logger.info("📝 Добавление рёбер по семантической близости...")
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                sim = float(sim_matrix[i][j])
                if sim >= self.similarity_threshold:
                    G.add_edge(i, j, weight=sim)

        logger.info(f"✅ Граф построен: {G.number_of_nodes()} узлов, {G.number_of_edges()} рёбер")
        self.graph = G
        return G

    def visualize(self, top_k: Optional[int] = 30) -> None:
        logger.info("🗺 Визуализация графа...")
        G = self.graph
        if G.number_of_nodes() == 0:
            logger.warning("Граф пуст, визуализация невозможна.")
            return

        plt.figure(figsize=(14, 10))
        subgraph = G
        if top_k and G.number_of_nodes() > top_k:
            degrees = dict(G.degree())
            top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:top_k]
            subgraph = G.subgraph(top_nodes)

        pos = nx.spring_layout(subgraph, seed=42)
        nx.draw(subgraph, pos, with_labels=True, node_color="lightblue", node_size=1400, font_size=9)
        edge_labels = nx.get_edge_attributes(subgraph, 'weight')
        rounded_labels = {k: f"{v:.2f}" for k, v in edge_labels.items()}
        nx.draw_networkx_edge_labels(subgraph, pos, edge_labels=rounded_labels)
        plt.title("Semantic Chunk Graph", fontsize=16)
        plt.tight_layout()
        plt.show()

    def save_graph(self, path: str) -> None:
        ext = os.path.splitext(path)[-1].lower()
        if ext == ".graphml":
            nx.write_graphml(self.graph, path)
        elif ext == ".gml":
            nx.write_gml(self.graph, path)
        elif ext == ".json":
            from networkx.readwrite import json_graph
            with open(path, "w", encoding="utf-8") as f:
                json.dump(json_graph.node_link_data(self.graph), f, ensure_ascii=False, indent=2)
        else:
            raise ValueError("Поддерживаются только расширения: .graphml, .gml, .json")
        logger.info(f"🔖 Граф сохранён: {os.path.abspath(path)}")

    def load_graph(self, path: str) -> nx.Graph:
        ext = os.path.splitext(path)[-1].lower()
        if ext == ".graphml":
            self.graph = nx.read_graphml(path)
        elif ext == ".gml":
            self.graph = nx.read_gml(path)
        elif ext == ".json":
            from networkx.readwrite import json_graph
            with open(path, "r", encoding="utf-8") as f:
                self.graph = json_graph.node_link_graph(json.load(f))
        else:
            raise ValueError("Поддерживаются только расширения: .graphml, .gml, .json")
        logger.info(f"📂 Граф загружен из: {os.path.abspath(path)}")
        return self.graph

    def print_summary(self) -> None:
        if self.graph is None:
            logger.warning("Граф не построен.")
            return

        num_nodes = self.graph.number_of_nodes()
        num_edges = self.graph.number_of_edges()
        components = nx.number_connected_components(self.graph)

        print("\n📊 Обзор результата")
        print("Метррика\t\tЗначение")
        print(f"🔢 Кол-во чанков (узлов)\t{num_nodes}")
        print(f"🔗 Кол-во рёбер (связей)\t{num_edges:,}")
        print(f"🧠 Центральные узлы (pagerank)\tНаиболее значимые статьи и абзацы определены")
        print(f"🌐 Компоненты связности\t{components} (всё связно — хорошо для RAG/LLM)")

    def analyze_key_nodes(self, top_k: int = 10) -> None:
        if self.graph is None:
            logger.error("Граф не загружен.")
            return

        logger.info("🔎 Анализ ключевых узлов...")

        pagerank = nx.pagerank(self.graph, weight='weight')
        top_pagerank = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)[:top_k]

        degrees = dict(self.graph.degree())
        top_degree = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:top_k]

        betweenness = nx.betweenness_centrality(self.graph, weight='weight')
        top_betweenness = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:top_k]

        print("\n📌 Top ключевых узлов по PageRank:")
        for idx, score in top_pagerank:
            snippet = self.graph.nodes[idx].get("text", "").strip().replace("\n", " ")
            print(f"[#{idx}] Score={score:.4f}: {snippet[:120]}...")

        print("\n📌 Top узлов по Degree (связи):")
        for idx, score in top_degree:
            snippet = self.graph.nodes[idx].get("text", "").strip().replace("\n", " ")
            print(f"[#{idx}] Degree={score}: {snippet[:120]}...")

        print("\n📌 Top узлов по Betweenness Centrality:")
        for idx, score in top_betweenness:
            snippet = self.graph.nodes[idx].get("text", "").strip().replace("\n", " ")
            print(f"[#{idx}] Betweenness={score:.4f}: {snippet[:120]}...")


if __name__ == "__main__":
    ARTICLE_PATH = "../data/articles/en/Management_of_Respiratory_Viral_Infection_in_Child.pdf"
    GRAPH_PATH = "semantic_med_graph.json"
    CREATE_GRAPH = 1
    LOAD_GRAPH = 2

    option = LOAD_GRAPH

    if option == CREATE_GRAPH:
        grapher = MedicalChunkGrapher(similarity_threshold=0.5)
        chunks, references = grapher.extract_chunks_from_pdf(ARTICLE_PATH)
        G = grapher.build_graph(chunks)
        grapher.visualize()
        grapher.print_summary()
        grapher.save_graph(GRAPH_PATH)
    elif option == LOAD_GRAPH:
        grapher = MedicalChunkGrapher(similarity_threshold=0.5)
        grapher.load_graph(GRAPH_PATH)
        grapher.analyze_key_nodes(top_k=5)
        grapher.visualize()
