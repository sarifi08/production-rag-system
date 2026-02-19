"""
Hybrid retrieval system combining dense (vector) and sparse (BM25) search.
Includes re-ranking for improved precision.
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from loguru import logger

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from rank_bm25 import BM25Okapi
import cohere

from config import get_settings


@dataclass
class RetrievalResult:
    """Result from retrieval with scores."""
    document: Document
    dense_score: float
    sparse_score: float
    hybrid_score: float
    rerank_score: Optional[float] = None


class DenseRetriever:
    """Vector-based dense retrieval using embeddings."""
    
    def __init__(
        self,
        embedding_model: str,
        vector_db_url: str,
        collection_name: str = "documents",
        api_key: str = ""
    ):
        self.embedding_model = embedding_model
        self.embeddings = OpenAIEmbeddings(model=embedding_model, api_key=api_key) if api_key else OpenAIEmbeddings(model=embedding_model)
        
        # Initialize Qdrant client
        self.client = QdrantClient(url=vector_db_url)
        self.collection_name = collection_name
        
        logger.info(f"Initialized Dense Retriever with {embedding_model}")
    
    def create_collection(self, vector_size: int = 3072):
        """Create or recreate vector collection."""
        try:
            self.client.delete_collection(self.collection_name)
        except:
            pass
        
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )
        logger.info(f"Created collection: {self.collection_name}")
    
    def index_documents(self, documents: List[Document]) -> int:
        """Index documents into vector database."""
        if not documents:
            return 0
        
        # Create vector store
        vectorstore = Qdrant.from_documents(
            documents=documents,
            embedding=self.embeddings,
            url=self.client._client.rest_uri,
            collection_name=self.collection_name,
        )
        
        logger.info(f"Indexed {len(documents)} documents")
        return len(documents)
    
    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        score_threshold: Optional[float] = None
    ) -> List[Tuple[Document, float]]:
        """Retrieve documents using dense vector search."""
        vectorstore = Qdrant(
            client=self.client,
            collection_name=self.collection_name,
            embeddings=self.embeddings
        )
        
        if score_threshold:
            results = vectorstore.similarity_search_with_score(
                query=query,
                k=top_k,
                score_threshold=score_threshold
            )
        else:
            results = vectorstore.similarity_search_with_score(
                query=query,
                k=top_k
            )
        
        logger.debug(f"Dense retrieval returned {len(results)} results")
        return results


class SparseRetriever:
    """BM25-based sparse retrieval."""
    
    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Document] = []
        self.tokenized_corpus: List[List[str]] = []
    
    def index_documents(self, documents: List[Document]):
        """Index documents for BM25 retrieval."""
        self.documents = documents
        
        # Tokenize corpus
        self.tokenized_corpus = [
            doc.page_content.lower().split()
            for doc in documents
        ]
        
        # Create BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        logger.info(f"Indexed {len(documents)} documents for BM25")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 20
    ) -> List[Tuple[Document, float]]:
        """Retrieve documents using BM25."""
        if self.bm25 is None:
            raise ValueError("BM25 index not initialized")
        
        # Tokenize query
        tokenized_query = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]
        
        # Return documents with scores
        results = [
            (self.documents[idx], float(scores[idx]))
            for idx in top_indices
        ]
        
        logger.debug(f"Sparse retrieval returned {len(results)} results")
        return results


class HybridRetriever:
    """Hybrid retrieval combining dense and sparse methods."""
    
    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        alpha: float = 0.5
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            dense_retriever: Dense vector retriever
            sparse_retriever: Sparse BM25 retriever
            alpha: Weight for combining scores (0=sparse only, 1=dense only)
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.alpha = alpha
        
        logger.info(f"Initialized Hybrid Retriever (alpha={alpha})")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        dense_top_k: Optional[int] = None,
        sparse_top_k: Optional[int] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve documents using hybrid search.
        
        Retrieves more documents from each method, then re-ranks and returns top_k.
        """
        # Retrieve more candidates from each method
        dense_k = dense_top_k or (top_k * 2)
        sparse_k = sparse_top_k or (top_k * 2)
        
        # Dense retrieval
        dense_results = self.dense_retriever.retrieve(query, top_k=dense_k)
        dense_docs = {
            doc.metadata.get("chunk_id", id(doc)): (doc, score)
            for doc, score in dense_results
        }
        
        # Sparse retrieval
        sparse_results = self.sparse_retriever.retrieve(query, top_k=sparse_k)
        sparse_docs = {
            doc.metadata.get("chunk_id", id(doc)): (doc, score)
            for doc, score in sparse_results
        }
        
        # Combine results with hybrid scoring
        all_doc_ids = set(dense_docs.keys()) | set(sparse_docs.keys())
        hybrid_results = []
        
        for doc_id in all_doc_ids:
            # Get dense score (normalize to 0-1)
            dense_doc, dense_score = dense_docs.get(
                doc_id,
                (None, 0.0)
            )
            dense_norm = self._normalize_score(dense_score, is_dense=True)
            
            # Get sparse score (normalize to 0-1)
            sparse_doc, sparse_score = sparse_docs.get(
                doc_id,
                (None, 0.0)
            )
            sparse_norm = self._normalize_score(sparse_score, is_dense=False)
            
            # Use whichever document we have
            doc = dense_doc or sparse_doc
            
            # Calculate hybrid score
            hybrid_score = (
                self.alpha * dense_norm +
                (1 - self.alpha) * sparse_norm
            )
            
            result = RetrievalResult(
                document=doc,
                dense_score=dense_norm,
                sparse_score=sparse_norm,
                hybrid_score=hybrid_score
            )
            hybrid_results.append(result)
        
        # Sort by hybrid score
        hybrid_results.sort(key=lambda x: x.hybrid_score, reverse=True)
        
        # Return top-k
        top_results = hybrid_results[:top_k]
        
        logger.info(
            f"Hybrid retrieval: {len(dense_results)} dense, "
            f"{len(sparse_results)} sparse, "
            f"{len(top_results)} final"
        )
        
        return top_results
    
    def _normalize_score(self, score: float, is_dense: bool) -> float:
        """Normalize scores to 0-1 range."""
        if is_dense:
            # Cosine similarity is already 0-1 for Qdrant
            return max(0.0, min(1.0, score))
        else:
            # BM25 scores need normalization (typically 0-10 range)
            return max(0.0, min(1.0, score / 10.0))


class Reranker:
    """Re-rank retrieved documents using a cross-encoder model."""
    
    def __init__(self, model: str = "rerank-english-v3.0", api_key: str = ""):
        self.model = model
        self.client = cohere.Client(api_key) if api_key else None
        
        if self.client:
            logger.info(f"Initialized Reranker with {model}")
        else:
            logger.warning("Reranker initialized without API key")
    
    def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5
    ) -> List[RetrievalResult]:
        """Re-rank results using cross-encoder."""
        if not self.client:
            logger.warning("Reranking skipped - no API key")
            return results[:top_k]
        
        # Prepare documents for reranking
        documents = [
            result.document.page_content
            for result in results
        ]
        
        # Call Cohere rerank API
        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=documents,
            top_n=top_k,
            return_documents=False
        )
        
        # Create reranked results
        reranked_results = []
        for item in response.results:
            original_result = results[item.index]
            original_result.rerank_score = item.relevance_score
            reranked_results.append(original_result)
        
        logger.info(f"Reranked {len(results)} -> {len(reranked_results)} results")
        return reranked_results


class ProductionRetriever:
    """Production-ready retrieval system with monitoring."""
    
    def __init__(self, settings: Optional[Any] = None):
        if settings is None:
            settings = get_settings()
        
        self.settings = settings
        
        # Initialize retrievers
        self.dense_retriever = DenseRetriever(
            embedding_model=settings.embedding_model,
            vector_db_url=settings.qdrant_url,
            api_key=settings.openai_api_key
        )
        
        self.sparse_retriever = SparseRetriever()
        
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            sparse_retriever=self.sparse_retriever,
            alpha=settings.hybrid_alpha
        )
        
        # Initialize reranker if API key is available
        self.reranker = None
        if settings.cohere_api_key:
            self.reranker = Reranker(
                model=settings.reranking_model,
                api_key=settings.cohere_api_key
            )
    
    def index_documents(self, documents: List[Document]):
        """Index documents in both dense and sparse indices."""
        logger.info(f"Indexing {len(documents)} documents...")
        
        # Index in vector DB
        self.dense_retriever.index_documents(documents)
        
        # Index in BM25
        self.sparse_retriever.index_documents(documents)
        
        logger.info("✅ Indexing complete")
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        use_reranking: bool = True
    ) -> List[RetrievalResult]:
        """Retrieve and optionally rerank documents."""
        top_k = top_k or self.settings.top_k
        rerank_k = self.settings.rerank_top_k
        
        # Hybrid retrieval
        results = self.hybrid_retriever.retrieve(query, top_k=top_k)
        
        # Reranking
        if use_reranking and self.reranker:
            results = self.reranker.rerank(query, results, top_k=rerank_k)
        
        return results


if __name__ == "__main__":
    print("✅ Retrieval module loaded successfully!")
    print("This module provides:")
    print("  - Dense retrieval (vector search)")
    print("  - Sparse retrieval (BM25)")
    print("  - Hybrid search")
    print("  - Re-ranking with Cohere")
