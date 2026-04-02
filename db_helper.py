
import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import openai_helper as oah
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH = os.path.join(BASE_DIR, "storage", "chroma_db")
COLLECTION_NAME = "resumes"

def get_vector_store():
    db = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    return vector_store, chroma_collection

def index_exists() -> bool:
    db = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    chroma_collection = db.get_or_create_collection(COLLECTION_NAME)
    count = chroma_collection.count()
    print("Existing index count:", count)
    return count > 0

def load_existing_index():
    vector_store, _ = get_vector_store()
    embed_model = create_embed_model()

    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        embed_model=embed_model,
    )
    return index

def build_new_index(documents):
    vector_store, chroma_collection = get_vector_store()
    embed_model = create_embed_model()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    after_count = chroma_collection.count()
    print("Collection count after build:", after_count)
    return index

def retrieve_chunks(index, query: str, top_k: int = 5, verbose: bool = False):
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
    )

    nodes = retriever.retrieve(query)

    if verbose:
        print("\n=== QUERY ===")
        print(query)

        print("\n=== RETRIEVED CHUNKS ===")
        for i, node in enumerate(nodes, start=1):
            if node.score is not None and node.score < 0.4:
                continue
            metadata = node.metadata
            text = node.text[:300]

            print(f"\n--- Result {i} ---")
            print("candidate_id:", metadata.get("candidate_id"))
            print("category:", metadata.get("category"))
            print("section:", metadata.get("section"))
            print("score:", getattr(node, "score", None))
            print("text:", text)

    return nodes

def create_embed_model():
    oah.validate_openai_config()
    return OpenAIEmbedding(
        model="text-embedding-3-small",
        api_key=oah.openai_api_key,
        api_base=oah.openai_base_url,
        embed_batch_size=1,
    )