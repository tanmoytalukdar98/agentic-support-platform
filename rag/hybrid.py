from pathlib import Path
from dotenv import load_dotenv
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

load_dotenv()

CHROMA_DIR = "rag/chroma_db"
POLICY_PATH = Path("data/refund_policy.md")


def get_hybrid_retriever() -> EnsembleRetriever:
    text = POLICY_PATH.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "Section"), ("##", "Subsection")]
    )
    docs = splitter.split_text(text)

    # 1. Sparse Keyword Retriever (BM25)
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = 3

    # 2. Dense Vector Retriever (Local HuggingFace + ChromaDB - 100% Free)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    if vectorstore._collection.count() == 0:
        vectorstore.add_documents(docs)

    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 3. Hybrid Ensemble (50% lexical + 50% semantic)
    return EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )