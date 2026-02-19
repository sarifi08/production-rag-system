"""
Monitoring and observability for the RAG system.
Tracks costs, latency, and system metrics.
"""
import time
from typing import Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from loguru import logger
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry
import json


@dataclass
class QueryMetrics:
    """Metrics for a single query."""
    query_id: str
    timestamp: datetime
    latency_ms: float
    retrieval_latency_ms: float
    llm_latency_ms: float
    num_chunks_retrieved: int
    num_chunks_reranked: int
    embedding_cost: float
    llm_cost: float
    total_cost: float
    success: bool
    error_message: Optional[str] = None


class CostTracker:
    """Track API costs for different models."""
    
    # Pricing per 1K tokens (as of Jan 2025)
    PRICING = {
        # OpenAI Embeddings
        "text-embedding-3-small": {"input": 0.00002},
        "text-embedding-3-large": {"input": 0.00013},
        "text-embedding-ada-002": {"input": 0.0001},
        
        # OpenAI LLMs
        "gpt-4-turbo-preview": {"input": 0.01, "output": 0.03},
        "gpt-4": {"input": 0.03, "output": 0.06},
        "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        
        # Anthropic
        "claude-3-opus": {"input": 0.015, "output": 0.075},
        "claude-3-sonnet": {"input": 0.003, "output": 0.015},
        "claude-3-haiku": {"input": 0.00025, "output": 0.00125},
        
        # Cohere
        "rerank-english-v3.0": {"per_search": 0.002},
    }
    
    def __init__(self):
        self.daily_cost = 0.0
        self.total_cost = 0.0
        self.cost_by_model: Dict[str, float] = {}
        
    def calculate_embedding_cost(
        self,
        model: str,
        num_tokens: int
    ) -> float:
        """Calculate cost for embedding generation."""
        if model not in self.PRICING:
            logger.warning(f"Unknown embedding model: {model}")
            return 0.0
            
        cost_per_1k = self.PRICING[model]["input"]
        cost = (num_tokens / 1000) * cost_per_1k
        self._add_cost(model, cost)
        return cost
    
    def calculate_llm_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        """Calculate cost for LLM generation."""
        if model not in self.PRICING:
            logger.warning(f"Unknown LLM model: {model}")
            return 0.0
            
        pricing = self.PRICING[model]
        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        total_cost = input_cost + output_cost
        self._add_cost(model, total_cost)
        return total_cost
    
    def calculate_rerank_cost(
        self,
        model: str,
        num_searches: int
    ) -> float:
        """Calculate cost for reranking."""
        if model not in self.PRICING:
            logger.warning(f"Unknown reranking model: {model}")
            return 0.0
            
        cost = num_searches * self.PRICING[model]["per_search"]
        self._add_cost(model, cost)
        return cost
    
    def _add_cost(self, model: str, cost: float):
        """Add cost to tracking."""
        self.total_cost += cost
        self.daily_cost += cost
        self.cost_by_model[model] = self.cost_by_model.get(model, 0.0) + cost
    
    def get_summary(self) -> Dict[str, Any]:
        """Get cost summary."""
        return {
            "total_cost": round(self.total_cost, 4),
            "daily_cost": round(self.daily_cost, 4),
            "cost_by_model": {
                k: round(v, 4) for k, v in self.cost_by_model.items()
            }
        }
    
    def reset_daily_cost(self):
        """Reset daily cost counter."""
        self.daily_cost = 0.0


class MetricsCollector:
    """Collect and export Prometheus metrics."""
    
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or CollectorRegistry()
        
        # Query metrics
        self.query_counter = Counter(
            "rag_queries_total",
            "Total number of queries",
            ["status"],
            registry=self.registry
        )
        
        self.query_latency = Histogram(
            "rag_query_latency_seconds",
            "Query latency in seconds",
            registry=self.registry
        )
        
        self.retrieval_latency = Histogram(
            "rag_retrieval_latency_seconds",
            "Retrieval latency in seconds",
            registry=self.registry
        )
        
        self.llm_latency = Histogram(
            "rag_llm_latency_seconds",
            "LLM generation latency in seconds",
            registry=self.registry
        )
        
        # Cost metrics
        self.cost_gauge = Gauge(
            "rag_cost_dollars",
            "Total cost in dollars",
            ["model"],
            registry=self.registry
        )
        
        # Retrieval metrics
        self.chunks_retrieved = Histogram(
            "rag_chunks_retrieved",
            "Number of chunks retrieved",
            registry=self.registry
        )
        
        self.cost_tracker = CostTracker()
    
    def record_query(self, metrics: QueryMetrics):
        """Record metrics for a query."""
        # Status counter
        status = "success" if metrics.success else "error"
        self.query_counter.labels(status=status).inc()
        
        # Latency histograms
        self.query_latency.observe(metrics.latency_ms / 1000)
        self.retrieval_latency.observe(metrics.retrieval_latency_ms / 1000)
        self.llm_latency.observe(metrics.llm_latency_ms / 1000)
        
        # Retrieval metrics
        self.chunks_retrieved.observe(metrics.num_chunks_retrieved)
        
        # Cost tracking
        self.cost_gauge.labels(model="total").set(metrics.total_cost)
        
        # Log to console
        logger.info(
            f"Query {metrics.query_id}: "
            f"latency={metrics.latency_ms:.0f}ms, "
            f"chunks={metrics.num_chunks_retrieved}, "
            f"cost=${metrics.total_cost:.4f}, "
            f"status={status}"
        )
        
        if not metrics.success:
            logger.error(f"Query failed: {metrics.error_message}")


class PerformanceMonitor:
    """Monitor query performance with timing utilities."""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics = metrics_collector
        self.current_query_id: Optional[str] = None
        self.timings: Dict[str, float] = {}
    
    def start_query(self, query_id: str):
        """Start timing a query."""
        self.current_query_id = query_id
        self.timings = {"start": time.time()}
    
    def mark(self, event: str):
        """Mark a timing event."""
        self.timings[event] = time.time()
    
    def end_query(
        self,
        num_chunks: int,
        embedding_cost: float,
        llm_cost: float,
        success: bool = True,
        error_message: Optional[str] = None
    ) -> QueryMetrics:
        """End query timing and record metrics."""
        end_time = time.time()
        
        # Calculate latencies
        total_latency = (end_time - self.timings["start"]) * 1000
        retrieval_latency = (
            (self.timings.get("retrieval_end", end_time) - 
             self.timings.get("retrieval_start", self.timings["start"])) * 1000
        )
        llm_latency = (
            (self.timings.get("llm_end", end_time) - 
             self.timings.get("llm_start", end_time)) * 1000
        )
        
        # Create metrics
        metrics = QueryMetrics(
            query_id=self.current_query_id or "unknown",
            timestamp=datetime.now(),
            latency_ms=total_latency,
            retrieval_latency_ms=retrieval_latency,
            llm_latency_ms=llm_latency,
            num_chunks_retrieved=num_chunks,
            num_chunks_reranked=0,  # Will be updated if reranking is used
            embedding_cost=embedding_cost,
            llm_cost=llm_cost,
            total_cost=embedding_cost + llm_cost,
            success=success,
            error_message=error_message
        )
        
        # Record metrics
        self.metrics.record_query(metrics)
        
        return metrics


# Global metrics collector instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get or create global metrics collector."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


if __name__ == "__main__":
    # Test cost tracking
    tracker = CostTracker()
    
    # Simulate some operations
    embedding_cost = tracker.calculate_embedding_cost("text-embedding-3-large", 5000)
    llm_cost = tracker.calculate_llm_cost("gpt-4-turbo-preview", 1000, 500)
    rerank_cost = tracker.calculate_rerank_cost("rerank-english-v3.0", 1)
    
    print("Cost Tracking Test:")
    print(json.dumps(tracker.get_summary(), indent=2))
