from pprint import pprint
from core.utils import pretty_print_json
from pdf2graph.utils import normalize_text
from medreader.toolkit.agentic_toolkit import AgenticToolkit, Chunks
from medreader.utils.mongo_serialization import serialize_chunk

TEST_TEXT = """
# Hepatitis A*

What are the
symptoms?
Fever, loss of appetite,
nausea, and abdominal
discomfort followed
by jaundice (yellowing of
skin and eyes). Children
under 6 years may not
have symptoms.
Symptoms may be mild
and last 1 -2 weeks or be
severe and last several
months.
Incubation period:
28 days from
contact with the
virus but can start
as soon as 15 days
or as long as 50
days after contact.
Infectious period:
Most contagious 2
weeks before start
of symptoms until 1
week after the start
of jaundice.
How is it spread?
Person-to-person
through contact with
the stool of an infected
person or through
eating/drinking
contaminated food or
water.
How to prevent spread
1) Talk to your health care
provider about immunization.
2) Wash hands after using the
washroom, changing diapers and
before eating.
3) Travelers going to developing
countries should be aware of how
to select food and drink to avoid
infection.
Exclusion
Recommendations
Exclude food handlers,
staff and students for
one week after the
start of jaundice or for
2 weeks after the start
of illness, whichever
starts first.
"""


def test_agentic_chunk_toolkit(toolkit: AgenticToolkit):
    header = normalize_text("Hepatitis A*")
    print(f"Поиск по {header}")
    chunks = toolkit.retrieve_chunks(metadata={"header": header})
    chunks = serialize_chunk(chunks)
    pprint(chunks, width=180)
    print(TEST_TEXT == chunks[0]['text'], len(TEST_TEXT), len(chunks[0]['text']))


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

    test_agentic_chunk_toolkit(AgenticToolkit(index))
