"""
Vector Store for Legal Documents
Implements hybrid search (semantic + BM25) for Lebanese legal corpus
"""

from typing import List, Dict, Optional, Tuple
from pathlib import Path
import json
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from rank_bm25 import BM25Okapi
from loguru import logger

import re

from src.rag.reranker import LegalDocumentReranker
from src.rag.embedding_factory import get_embeddings
from src.rag.ensemble_retriever import EnsembleRetriever


_AR_MARKS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")  # diacritics, tatweel
_AR_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_NON_WORD = re.compile(r"[^\w\s]")
_ARTICLES = ("وال", "بال", "كال", "فال", "لل", "ال")
_SUFFIXES = ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي")  # "ية" and "ة" become "يه" and "ه"


def light_stem(word: str) -> str:
    """Light Arabic stemming in the manner of Larkey et al.'s light10: drop the conjunction
    و (if at least three letters remain), then one definite-article prefix (if at least two
    remain), then each listed suffix once (if at least two remain). Latin words are unchanged."""
    if len(word) > 3 and word.startswith("و"):
        word = word[1:]
    for p in _ARTICLES:
        if word.startswith(p) and len(word) - len(p) >= 2:
            word = word[len(p):]
            break
    for s in _SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= 2:
            word = word[:-len(s)]
    return word


def bm25_tokens(text: str) -> List[str]:
    """Tokens for BM25: Arabic letters normalized (hamza forms, alif maqsura, ta marbuta),
    diacritics and punctuation removed, each word light-stemmed."""
    text = _NON_WORD.sub(" ", _AR_MARKS.sub("", text or "").translate(_AR_LETTERS)).lower()
    return [light_stem(w) for w in text.split()]


class LegalVectorStore:
    """Vector store with hybrid search for legal documents."""

    def __init__(
        self,
        persist_directory: str = None,
        embedding_provider: str = "huggingface",  # "huggingface", "google", "openai"
        embedding_model: str = None,
        use_reranking: bool = True,
    ):
        # The index folder can be chosen with VECTORSTORE_DIR without changing callers.
        self.persist_directory = Path(persist_directory or os.getenv(
            "VECTORSTORE_DIR", "./data_processed/vectorstore"))
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.use_reranking = use_reranking
        self.embedding_provider = embedding_provider

        # An index must be queried with the model that built it: build_index.py records
        # that model in index_info.json, which is read here when no model is given.
        info = self.index_info()
        if embedding_model is None and info.get("embedding_model"):
            embedding_model = info["embedding_model"]
        self.embedding_model = embedding_model

        # Initialize embeddings using factory
        logger.info(f"Loading embeddings from provider: {embedding_provider}")
        self.embeddings = get_embeddings(
            provider=embedding_provider,
            model_name=embedding_model
        )

        # Initialize Chroma vector store
        self.vectorstore = None
        self.bm25_retriever = None
        self.hybrid_retriever = None

        # Hybrid-retrieval candidate pool + fusion weights. The pool must be large
        # enough that a gold article ranked >10 by either retriever is still a
        # candidate for reranking/fusion — the old fixed (semantic 10 / BM25 5) capped
        # what could ever be surfaced. Tunable via reconfigure_hybrid() for sweeps.
        self.candidate_k = 30
        # BM25 tokenization: whitespace split (default), or light Arabic stemming when
        # BM25_ARABIC_STEM=1 (being evaluated on 15 November 2026).
        self.bm25_tokenize = bm25_tokens if os.getenv("BM25_ARABIC_STEM", "0") == "1" else str.split
        self.hybrid_weights: Tuple[float, float] = (0.5, 0.5)

        # All indexed documents (kept for BM25 over a filtered pool, e.g. rulings only),
        # and one BM25 index per filter, built on first use.
        self._all_docs: List[Document] = []
        self._bm25_pools: Dict[tuple, Tuple[Optional[BM25Okapi], List[Document]]] = {}

        # Initialize reranker (lazy loading)
        self.reranker = None
        if use_reranking:
            try:
                self.reranker = LegalDocumentReranker()
                if self.reranker.is_available():
                    logger.info("✓ Reranking enabled")
                else:
                    logger.warning("Reranking requested but not available")
                    self.use_reranking = False
            except Exception as e:
                logger.warning(f"Reranker initialization failed: {e}")
                self.use_reranking = False

        logger.info(f"✓ Initialized LegalVectorStore with {embedding_provider} embeddings")

    def index_info(self) -> Dict:
        """The description that build_index.py stores with the index (empty for old indexes)."""
        path = self.persist_directory / "index_info.json"
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception as e:  # pragma: no cover
                logger.warning(f"Could not read {path}: {e}")
        return {}

    def load_documents_from_chunks(
        self, chunks_file: str = "./data_processed/documents/processed_chunks.json"
    ) -> List[Document]:
        """
        Load processed chunks as LangChain Documents.

        Supports both JSON array format and JSONL format.
        """

        chunks_path = Path(chunks_file)
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found: {chunks_file}. Run preprocessing first."
            )

        # Determine format by file extension
        is_jsonl = chunks_path.suffix.lower() == ".jsonl"

        chunks_data = []

        if is_jsonl:
            # Load JSONL format (one JSON object per line)
            logger.info(f"Loading JSONL format from: {chunks_file}")
            with open(chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        chunks_data.append(json.loads(line))
        else:
            # Load JSON array format (legacy)
            logger.info(f"Loading JSON format from: {chunks_file}")
            with open(chunks_path, "r", encoding="utf-8") as f:
                chunks_data = json.load(f)

        documents = []
        for chunk in chunks_data:
            # Support both old and new format
            # Old format: article_number, language, document_source
            # New format: chunk_id, chunk_type, text, metadata

            if "chunk_id" in chunk:
                # New format from document preprocessing agent
                metadata = chunk.get("metadata", {})
                metadata["chunk_id"] = chunk["chunk_id"]
                metadata["chunk_type"] = chunk["chunk_type"]
                text = chunk["text"]
            else:
                # Old format (legacy)
                metadata = {
                    "article_number": chunk.get("article_number"),
                    "language": chunk.get("language"),
                    "document_source": chunk.get("document_source"),
                    "chunk_index": chunk.get("chunk_index"),
                    **chunk.get("metadata", {}),
                }
                text = chunk["text"]

            # Clean metadata: Chroma only accepts str, int, float, bool, or lists of these primitives
            cleaned_metadata = {}
            for key, value in metadata.items():
                # Skip empty lists
                if isinstance(value, list) and len(value) == 0:
                    continue

                # Handle dictionaries - convert to JSON string
                if isinstance(value, dict):
                    # Check if dict contains only empty lists
                    if all(isinstance(v, list) and len(v) == 0 for v in value.values()):
                        continue  # Skip dicts with only empty lists
                    # Convert non-empty dicts to JSON string
                    cleaned_metadata[key] = json.dumps(value, ensure_ascii=False)
                    continue

                # Handle lists - check if they contain only primitives
                if isinstance(value, list):
                    # Check if list contains objects/dicts
                    if any(isinstance(item, (dict, list)) for item in value):
                        # Convert list of objects to JSON string
                        cleaned_metadata[key] = json.dumps(value, ensure_ascii=False)
                    else:
                        # List of primitives is OK
                        cleaned_metadata[key] = value
                    continue

                # Primitives are OK
                cleaned_metadata[key] = value

            doc = Document(page_content=text, metadata=cleaned_metadata)
            documents.append(doc)

        logger.info(f"Loaded {len(documents)} documents from chunks")
        return documents

    def build_vectorstore(self, documents: List[Document]) -> None:
        """Build Chroma vector store from documents (a clean, from-scratch rebuild)."""

        logger.info(f"Building vector store with {len(documents)} documents...")

        # Wipe any existing persisted collection first. Chroma.from_documents APPENDS
        # to an existing collection at persist_directory, so re-running the build
        # without this would duplicate every document (e.g. adding a new code would
        # leave two copies of every old article). Removing the directory guarantees
        # an idempotent, reproducible rebuild.
        import shutil
        if self.persist_directory.exists():
            shutil.rmtree(self.persist_directory, ignore_errors=True)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Create Chroma vectorstore — cosine distance so similarity = 1 - score is correct
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_name="lebanese_legal_docs",
            collection_metadata={"hnsw:space": "cosine"},
        )

        logger.info("Vector store built successfully")

    def build_bm25_retriever(self, documents: List[Document]) -> None:
        """Build BM25 keyword retriever."""

        logger.info("Building BM25 retriever...")

        self.bm25_retriever = BM25Retriever.from_documents(documents, preprocess_func=self.bm25_tokenize)
        self.bm25_retriever.k = 5  # Return top 5 documents

        logger.info("BM25 retriever built successfully")

    def build_hybrid_retriever(self, documents: List[Document],
                               weights: Optional[Tuple[float, float]] = None,
                               candidate_k: Optional[int] = None) -> None:
        """Build hybrid retriever combining semantic + BM25.

        candidate_k is the per-retriever candidate pool feeding the ensemble +
        reranker. Both sub-retrievers use it so a gold ranked >10 by either can still
        surface (the old fixed semantic=10 / BM25=5 made those unreachable).
        """

        if self.vectorstore is None:
            raise ValueError("Vector store not built. Call build_vectorstore() first.")

        candidate_k = candidate_k or self.candidate_k
        weights = weights or self.hybrid_weights
        self._all_docs = list(documents)
        self._bm25_pools = {}
        logger.info(f"Building hybrid retriever (candidate_k={candidate_k}, weights={weights})...")

        # Semantic retriever — large candidate pool for fusion/reranking.
        semantic_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": candidate_k}
        )

        # BM25 retriever
        if self.bm25_retriever is None:
            self.build_bm25_retriever(documents)
        self.bm25_retriever.k = candidate_k  # match the pool (was fixed at 5)

        # Ensemble retriever (hybrid)
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[semantic_retriever, self.bm25_retriever],
            weights=list(weights),
        )

        logger.info("Hybrid retriever built successfully")

    def reconfigure_hybrid(self, weights: Optional[Tuple[float, float]] = None,
                           candidate_k: Optional[int] = None) -> None:
        """Update fusion weights / candidate pool and rebuild the hybrid retriever
        from the documents already in Chroma. Used by the retrieval-tuning sweep."""
        if weights is not None:
            self.hybrid_weights = weights
        if candidate_k is not None:
            self.candidate_k = candidate_k
        self._rebuild_hybrid_retriever_from_chroma()

    def _rebuild_hybrid_retriever_from_chroma(self) -> None:
        """Rebuild BM25 + hybrid retriever using documents already in Chroma."""
    
        try:
            logger.info("Rebuilding hybrid retriever from Chroma documents...")
        
            # Fetch all documents directly from the Chroma collection
            collection = self.vectorstore._collection
            result = collection.get(include=["documents", "metadatas"])
        
            if not result["documents"]:
                logger.warning("No documents found in Chroma collection. Hybrid retriever not built.")
                return
        
            # Reconstruct LangChain Document objects
            documents = [
                Document(page_content=text, metadata=meta or {})
                for text, meta in zip(result["documents"], result["metadatas"])
            ]
        
            logger.info(f"Retrieved {len(documents)} documents from Chroma for BM25 rebuild")
        
            # Rebuild BM25 + hybrid retriever (uses self.candidate_k / self.hybrid_weights)
            self.bm25_retriever = None  # force a fresh BM25 with the current pool size
            self.build_hybrid_retriever(documents)
            logger.info("✓ Hybrid retriever rebuilt successfully")
        
        except Exception as e:
            logger.warning(f"Could not rebuild hybrid retriever: {e}. Falling back to semantic-only search.")

    def load_vectorstore(self) -> None:
        """Load existing vector store from disk."""

        if not self.persist_directory.exists():
            raise FileNotFoundError(
                f"Vector store not found at {self.persist_directory}. Build it first."
            )

        logger.info("Loading vector store from disk...")

        self.vectorstore = Chroma(
            persist_directory=str(self.persist_directory),
            embedding_function=self.embeddings,
            collection_name="lebanese_legal_docs",
            collection_metadata={"hnsw:space": "cosine"},
        )

        logger.info("Vector store loaded successfully")
        self._rebuild_hybrid_retriever_from_chroma()

    def semantic_search(
        self, query: str, k: int = 5, filter_dict: Optional[Dict] = None, score_threshold: float = 0.6
    ) -> List[Document]:
        """Perform semantic similarity search with score threshold.

        Args:
            query: Search query
            k: Number of results to return
            filter_dict: Metadata filters
            score_threshold: Minimum similarity score (0-1). Default 0.6.
                           Only documents with similarity >= threshold are returned.
        """

        if self.vectorstore is None:
            self.load_vectorstore()

        # Get results with scores
        search_kwargs = {"k": k * 2}  # Retrieve more to filter by threshold
        if filter_dict:
            # Chroma's similarity_search_with_score requires the $eq operator form
            search_kwargs["filter"] = {
                k: {"$eq": v} for k, v in filter_dict.items()
            }

        results_with_scores = self.vectorstore.similarity_search_with_score(query, **search_kwargs)

        # Filter by threshold and convert to documents
        filtered_results = []
        for doc, score in results_with_scores:
            # Note: Chroma returns distance, not similarity. Lower is better.
            # For cosine similarity: similarity = 1 - distance
            similarity = 1 - score
            if similarity >= score_threshold:
                filtered_results.append(doc)
                logger.debug(f"Document score: {similarity:.3f} (above threshold {score_threshold})")
            else:
                logger.debug(f"Document score: {similarity:.3f} (below threshold {score_threshold}, filtered out)")

        # Limit to k results
        results = filtered_results[:k]

        logger.info(f"Semantic search returned {len(results)} results (filtered from {len(results_with_scores)} by threshold {score_threshold})")
        return results

    @staticmethod
    def _chroma_filter(filter_dict: Dict) -> Dict:
        parts = [{key: {"$eq": val}} for key, val in filter_dict.items()]
        return parts[0] if len(parts) == 1 else {"$and": parts}

    def _bm25_pool(self, filter_dict: Dict):
        """BM25 index over the documents that satisfy the filter (built once per filter)."""
        key = tuple(sorted(filter_dict.items()))
        if key not in self._bm25_pools:
            docs = [d for d in self._all_docs
                    if all(d.metadata.get(k) == v for k, v in filter_dict.items())]
            index = BM25Okapi([self.bm25_tokenize(d.page_content) for d in docs]) if docs else None
            self._bm25_pools[key] = (index, docs)
        return self._bm25_pools[key]

    def bm25_ranking(self, query: str, n: int, filter_dict: Dict) -> List[Document]:
        """The top `n` documents of the filtered pool by BM25 score (zero scores left out)."""
        index, docs = self._bm25_pool(filter_dict)
        if index is None:
            return []
        scores = index.get_scores(self.bm25_tokenize(query))
        order = sorted((i for i in range(len(docs)) if scores[i] > 0),
                       key=lambda i: scores[i], reverse=True)[:n]
        return [docs[i] for i in order]

    def filtered_hybrid_search(self, query: str, k: int, filter_dict: Dict) -> List[Document]:
        """Hybrid search restricted to the documents that satisfy `filter_dict`.

        Both rankings are computed inside the filtered pool: the dense ranking with a
        Chroma metadata filter, and BM25 over the pool only (documents with a zero BM25
        score are left out, since they share no term with the query). The two rankings are
        fused with the same weighted reciprocal-rank score as the global hybrid retriever.
        Searching inside the pool matters for small pools such as the court rulings, which
        rarely reach the top of a search over the whole index.
        """
        w_dense, w_bm25 = self.hybrid_weights
        n = max(self.candidate_k, k)
        dense = self.vectorstore.similarity_search(query, k=n, filter=self._chroma_filter(filter_dict))
        sparse = self.bm25_ranking(query, n, filter_dict)
        fused: Dict[str, Dict] = {}
        for ranking, weight in ((dense, w_dense), (sparse, w_bm25)):
            for rank, doc in enumerate(ranking, 1):
                key = doc.page_content[:100]
                entry = fused.setdefault(key, {"doc": doc, "score": 0.0})
                entry["score"] += weight / rank
        ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)
        return [e["doc"] for e in ranked[:k]]

    def hybrid_search(self, query: str, k: int = 5) -> List[Document]:
        """Perform hybrid search (semantic + BM25)."""

        if self.hybrid_retriever is None:
            raise ValueError(
                "Hybrid retriever not built. Call build_hybrid_retriever() first."
            )

        # Try the new API first, fall back to old API
        try:
            results = self.hybrid_retriever.invoke(query)[:k]
        except AttributeError:
            results = self.hybrid_retriever.get_relevant_documents(query)[:k]

        logger.info(f"Hybrid search returned {len(results)} results")
        return results

    def search(
        self,
        query: str,
        k: int = 5,
        strategy: str = "hybrid",
        filter_dict: Optional[Dict] = None,
        use_reranking: bool = None,
        score_threshold: float = 0.6,
    ) -> List[Document]:
        """
        Search documents using specified strategy.

        Args:
            query: Search query
            k: Number of results to return
            strategy: 'semantic', 'bm25', or 'hybrid'
            filter_dict: Metadata filters (only for semantic search)
            use_reranking: Override default reranking setting
            score_threshold: Minimum similarity score (0-1). Default 0.6.

        Returns:
            List of most relevant documents
        """

        # Determine if we should use reranking
        should_rerank = (
            use_reranking if use_reranking is not None else self.use_reranking
        )

        # Retrieve more documents if reranking (to have candidates)
        retrieve_k = k * 2 if should_rerank else k

        # Initial retrieval
        if strategy == "semantic":
            results = self.semantic_search(query, k=retrieve_k, filter_dict=filter_dict, score_threshold=score_threshold)
        elif strategy == "hybrid":
            if filter_dict and self._all_docs:
                # Search inside the filtered pool (e.g. articles only, or rulings only).
                results = self.filtered_hybrid_search(query, k=retrieve_k, filter_dict=filter_dict)
            elif self.hybrid_retriever is not None:
                results = self.hybrid_search(query, k=retrieve_k)
                if filter_dict:
                    results = [
                        d for d in results
                        if all(d.metadata.get(k) == v for k, v in filter_dict.items())
                    ]
            else:
                logger.warning("Hybrid retriever not available, falling back to semantic search.")
                results = self.semantic_search(query, k=retrieve_k, filter_dict=filter_dict, score_threshold=score_threshold)
        elif strategy == "bm25":
            if filter_dict and self._all_docs:
                results = self.bm25_ranking(query, retrieve_k, filter_dict)
            elif self.bm25_retriever is not None:
                self.bm25_retriever.k = retrieve_k
                results = self.bm25_retriever.invoke(query)
            else:
                raise ValueError("BM25 retriever not built")
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Apply reranking if enabled
        if should_rerank and self.reranker and self.reranker.is_available():
            logger.debug(f"Reranking {len(results)} documents → top {k}")
            results = self.reranker.rerank(query, results, top_k=k)
        else:
            results = results[:k]

        return results

    def multi_search(
        self,
        queries: List[str],
        k: int = 5,
        strategy: str = "hybrid",
        filter_dict: Optional[Dict] = None,
        use_reranking: bool = None,
        score_threshold: float = 0.0,
        rrf_k: int = 60,
    ) -> List[Document]:
        """Run several query variants and fuse the results with Reciprocal Rank Fusion.

        RRF score(doc) = Σ_variants 1 / (rrf_k + rank). This boosts documents that
        rank well across multiple phrasings/translations of the query — used for
        cross-lingual and multi-query retrieval to lift recall.
        """
        queries = [q for q in queries if q and q.strip()]
        if len(queries) <= 1:
            return self.search(queries[0] if queries else "", k=k, strategy=strategy,
                               filter_dict=filter_dict, use_reranking=use_reranking,
                               score_threshold=score_threshold)

        from collections import defaultdict
        scores: Dict[str, float] = defaultdict(float)
        docmap: Dict[str, Document] = {}
        # Retrieve a deeper pool per variant so fusion has material to work with.
        per_variant_k = max(k, 8)
        for q in queries:
            results = self.search(query=q, k=per_variant_k, strategy=strategy,
                                  filter_dict=filter_dict, use_reranking=use_reranking,
                                  score_threshold=score_threshold)
            for rank, doc in enumerate(results, 1):
                key = "|".join(str(doc.metadata.get(f, "")) for f in
                               ("document_id", "article_number", "document_language")) \
                      or doc.page_content[:80]
                scores[key] += 1.0 / (rrf_k + rank)
                docmap[key] = doc

        ranked = sorted(scores, key=scores.get, reverse=True)
        return [docmap[key] for key in ranked[:k]]


def build_vectorstore_pipeline(
    chunks_files: List[str] = None,
    persist_directory: str = "./data/vectorstore"
):
    """
    Complete pipeline to build vector store from multiple sources.

    Args:
        chunks_files: List of paths to chunks files (JSONL or JSON). Auto-detects if None.
        persist_directory: Where to save the vectorstore

    Returns:
        LegalVectorStore instance ready for use
    """

    logger.info("Starting vector store build pipeline...")

    # Auto-detect chunks files if not specified
    if chunks_files is None:
        chunks_files = []

        # Check multiple possible locations
        possible_sources = [
            Path("data/processed_use_cases/vector_store_ready/all_documents.jsonl"),
            Path("data/processed_documents/vector_store_ready/all_documents.jsonl"),
            Path("data/processed_AR/vector_store_ready/all_documents.jsonl"),
            Path("data/processed_FR/vector_store_ready/all_documents.jsonl"),
            Path("data/processed_ENG/vector_store_ready/all_documents.jsonl"),
            Path("./data_processed/documents/processed_chunks.json"),  # Legacy
        ]

        for source in possible_sources:
            if source.exists():
                chunks_files.append(str(source))
                logger.info(f"✓ Found chunks: {source}")

        if not chunks_files:
            raise FileNotFoundError(
                "No chunks files found. Please run preprocessing first:\n"
                "  python scripts/process_use_cases.py\n"
                "  python scripts/process_legal_documents.py\n"
                "Or specify chunks_files parameter."
            )

    # Ensure it's a list
    if isinstance(chunks_files, str):
        chunks_files = [chunks_files]

    # Initialize vector store
    vs = LegalVectorStore(
        persist_directory=persist_directory,
        embedding_provider="huggingface",  # Multilingual for Arabic
        use_reranking=True,
    )

    # Load processed chunks from all sources
    all_documents = []

    for chunks_file in chunks_files:
        logger.info(f"Loading chunks from: {chunks_file}")
        documents = vs.load_documents_from_chunks(chunks_file=chunks_file)
        all_documents.extend(documents)
        logger.info(f"  → Loaded {len(documents)} documents")

    logger.info(f"✓ Total documents loaded: {len(all_documents)}")

    # Build vector store
    vs.build_vectorstore(all_documents)

    # Build hybrid retriever
    vs.build_hybrid_retriever(all_documents, weights=(0.5, 0.5))

    logger.info("✓ Vector store pipeline complete!")

    return vs


if __name__ == "__main__":
    build_vectorstore_pipeline()
