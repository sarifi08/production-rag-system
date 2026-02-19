"""
Main RAG Pipeline - Orchestrates the complete system.
"""
from typing import List, Optional, Dict, Any
import uuid
from loguru import logger

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from config import get_settings
from src.ingestion.pipeline import MultiModalIngestionPipeline
from src.retrieval.hybrid_search import ProductionRetriever, RetrievalResult
from src.monitoring.cost_tracker import (
    PerformanceMonitor,
    get_metrics_collector
)


class ProductionRAGPipeline:
    """
    Production-ready RAG pipeline with:
    - Multi-modal ingestion
    - Hybrid retrieval
    - Re-ranking
    - Cost tracking
    - Performance monitoring
    """
    
    def __init__(self, settings: Optional[Any] = None):
        if settings is None:
            settings = get_settings()
        
        self.settings = settings
        
        # Initialize components
        self.ingestion_pipeline = MultiModalIngestionPipeline(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            enable_ocr=True
        )
        
        self.retriever = ProductionRetriever(settings)
        
        self.llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0,
            api_key=settings.openai_api_key
        )
        
        # Monitoring
        self.metrics_collector = get_metrics_collector()
        self.monitor = PerformanceMonitor(self.metrics_collector)
        
        # Prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant. Answer the user's question based on the provided context.
            
If the context doesn't contain enough information to answer the question, say so clearly.
Always cite which sources you used by referencing the source filenames.

Context:
{context}"""),
            ("user", "{question}")
        ])
        
        logger.info("✅ Production RAG Pipeline initialized")
    
    def ingest_documents(
        self,
        directory_path: str,
        file_patterns: Optional[List[str]] = None
    ) -> int:
        """
        Ingest documents from a directory.
        
        Returns:
            Number of document chunks created
        """
        logger.info(f"Starting ingestion from {directory_path}")
        
        # Ingest and chunk documents
        documents = self.ingestion_pipeline.ingest_directory(
            directory_path=directory_path,
            file_patterns=file_patterns
        )
        
        if not documents:
            logger.warning("No documents ingested")
            return 0
        
        # Deduplicate
        documents = self.ingestion_pipeline.deduplicate_documents(documents)
        
        # Index documents
        self.retriever.index_documents(documents)
        
        logger.info(f"✅ Ingested and indexed {len(documents)} document chunks")
        return len(documents)
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        use_reranking: bool = True,
        return_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            question: User question
            top_k: Number of documents to retrieve
            use_reranking: Whether to use reranking
            return_sources: Whether to return source documents
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        query_id = str(uuid.uuid4())[:8]
        logger.info(f"Query [{query_id}]: {question}")
        
        # Start monitoring
        self.monitor.start_query(query_id)
        
        try:
            # Retrieve documents
            self.monitor.mark("retrieval_start")
            results = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                use_reranking=use_reranking
            )
            self.monitor.mark("retrieval_end")
            
            if not results:
                return {
                    "answer": "I couldn't find any relevant information to answer your question.",
                    "sources": [],
                    "query_id": query_id
                }
            
            # Prepare context
            context = self._format_context(results)
            
            # Generate answer
            self.monitor.mark("llm_start")
            prompt = self.prompt_template.format_messages(
                context=context,
                question=question
            )
            
            response = self.llm.invoke(prompt)
            answer = response.content
            self.monitor.mark("llm_end")
            
            # Calculate costs (simplified - you'd track tokens properly)
            embedding_cost = 0.001  # Approximate
            llm_cost = 0.01  # Approximate
            
            # End monitoring
            metrics = self.monitor.end_query(
                num_chunks=len(results),
                embedding_cost=embedding_cost,
                llm_cost=llm_cost,
                success=True
            )
            
            # Prepare response
            response_dict = {
                "answer": answer,
                "query_id": query_id,
                "num_sources": len(results),
                "total_cost": metrics.total_cost,
                "latency_ms": metrics.latency_ms
            }
            
            if return_sources:
                response_dict["sources"] = [
                    {
                        "content": r.document.page_content[:200] + "...",
                        "source": r.document.metadata.get("source", "unknown"),
                        "score": r.rerank_score or r.hybrid_score
                    }
                    for r in results
                ]
            
            return response_dict
            
        except Exception as e:
            logger.error(f"Query failed: {e}")
            self.monitor.end_query(
                num_chunks=0,
                embedding_cost=0.0,
                llm_cost=0.0,
                success=False,
                error_message=str(e)
            )
            raise
    
    def _format_context(self, results: List[RetrievalResult]) -> str:
        """Format retrieval results into context string."""
        context_parts = []
        
        for i, result in enumerate(results, 1):
            source = result.document.metadata.get("source", "unknown")
            content = result.document.page_content
            score = result.rerank_score or result.hybrid_score
            
            context_parts.append(
                f"[Source {i}] (relevance: {score:.2f}) - {source}\n{content}\n"
            )
        
        return "\n---\n".join(context_parts)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        cost_summary = self.metrics_collector.cost_tracker.get_summary()
        
        return {
            "system": "Production RAG",
            "version": "0.1.0",
            "costs": cost_summary,
            "settings": {
                "embedding_model": self.settings.embedding_model,
                "llm_model": self.settings.llm_model,
                "top_k": self.settings.top_k,
                "hybrid_alpha": self.settings.hybrid_alpha
            }
        }


if __name__ == "__main__":
    # Quick test
    print("✅ Production RAG Pipeline ready!")
    print("\nTo use:")
    print("1. pipeline = ProductionRAGPipeline()")
    print("2. pipeline.ingest_documents('data/raw')")
    print("3. result = pipeline.query('Your question here')")
    print("4. print(result['answer'])")
