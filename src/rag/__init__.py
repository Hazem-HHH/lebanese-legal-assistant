"""RAG Pipeline for Legal Documents.

The heavy modules (Chroma, sentence-transformers) are imported only when one of these names
is used, so that light modules such as src.rag.query_expansion can be imported on their own.
"""

__all__ = [
    "LegalVectorStore",
    "build_vectorstore_pipeline",
    "LegalDocumentReranker",
    "rerank_documents",
]


def __getattr__(name):
    if name in ("LegalVectorStore", "build_vectorstore_pipeline"):
        from src.rag import vectorstore
        return getattr(vectorstore, name)
    if name in ("LegalDocumentReranker", "rerank_documents"):
        from src.rag import reranker
        return getattr(reranker, name)
    raise AttributeError(f"module 'src.rag' has no attribute {name!r}")
