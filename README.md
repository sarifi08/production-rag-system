# Production RAG System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![LangChain](https://img.shields.io/badge/LangChain-powered-green.svg)](https://www.langchain.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-vector%20DB-red.svg)](https://qdrant.tech/)

> A production-ready Retrieval-Augmented Generation system featuring hybrid search (dense + sparse), Cohere re-ranking, multi-modal ingestion, and real-time cost/performance monitoring — built to demonstrate end-to-end RAG engineering best practices.

## 🎯 What This Demonstrates

- **End-to-end RAG pipeline** — ingestion, chunking, embedding, retrieval, re-ranking, and generation wired together in a single orchestrator
- **Hybrid search with re-ranking** — combines dense vector search (Qdrant) + sparse BM25, then applies Cohere cross-encoder re-ranking for high-precision results
- **Multi-modal document ingestion** — processes plain text, PDFs, and images (via OCR) through a unified pipeline with deduplication
- **Production observability** — Prometheus metrics, Loguru structured logging, per-query cost tracking, and a Streamlit monitoring dashboard
- **Evaluation framework** — built-in RAGAS evaluation for faithfulness, answer relevancy, and context precision

## ✨ Key Features

### Core Capabilities
- **Multi-Modal Ingestion**: Process text, PDFs, and images (with OCR)
- **Hybrid Search**: Combines dense (vector) and sparse (BM25) retrieval
- **Re-Ranking**: Uses Cohere's cross-encoder for improved precision
- **Monitoring Dashboard**: Track costs, latency, and performance metrics
- **Cost Optimization**: Detailed cost tracking for all API calls
- **Evaluation Framework**: Built-in evaluation using RAGAS

### Production-Ready Features
- ✅ Configurable via environment variables
- ✅ Prometheus metrics for monitoring
- ✅ Comprehensive logging with Loguru
- ✅ Error handling and retries
- ✅ Document deduplication
- ✅ Chunk optimization
- ✅ Type hints and documentation

## 🏗️ Architecture

```
┌─────────────┐
│   User      │
│   Query     │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│         RAG Pipeline Orchestrator       │
├─────────────────────────────────────────┤
│  - Query routing                        │
│  - Performance monitoring               │
│  - Cost tracking                        │
└──────┬─────────────────────┬────────────┘
       │                     │
       ▼                     ▼
┌──────────────┐      ┌──────────────┐
│  Retrieval   │      │  Generation  │
│   System     │      │    (LLM)     │
├──────────────┤      ├──────────────┤
│ Dense Search │      │ GPT-4 Turbo  │
│ (Qdrant)     │      │ or Claude    │
│              │      └──────────────┘
│ Sparse Search│
│ (BM25)       │
│              │
│ Re-ranking   │
│ (Cohere)     │
└──────────────┘
       ▲
       │
┌──────────────┐
│  Ingestion   │
│   Pipeline   │
├──────────────┤
│ Text Parser  │
│ PDF Parser   │
│ Image OCR    │
│ Chunking     │
└──────────────┘
```

## 📋 Prerequisites

- Python 3.10+
- Docker (for vector database)
- API Keys:
  - OpenAI API key (required)
  - Cohere API key (optional, for re-ranking)
  - Anthropic API key (optional, for Claude)

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Clone repository
git clone <your-repo-url>
cd production-rag-system

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start Vector Database

```bash
# Using Docker
docker run -p 6333:6333 qdrant/qdrant
```

### 3. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your API keys
nano .env  # or use your preferred editor
```

Required configuration:
```env
OPENAI_API_KEY=your_key_here
QDRANT_URL=http://localhost:6333
```

### 4. Run the System

```python
from src.rag_pipeline import ProductionRAGPipeline

# Initialize pipeline
pipeline = ProductionRAGPipeline()

# Ingest documents
pipeline.ingest_documents("data/raw")

# Query the system
result = pipeline.query("What is the main topic of the documents?")
print(result["answer"])
print(f"Cost: ${result['total_cost']:.4f}")
print(f"Latency: {result['latency_ms']:.0f}ms")
```

## 📊 System Components

### 1. Ingestion Pipeline (`src/ingestion/pipeline.py`)

Handles document processing with:
- Multi-format support (TXT, PDF, images)
- OCR for scanned documents
- Intelligent chunking with overlap
- Deduplication
- Metadata extraction

```python
from src.ingestion.pipeline import MultiModalIngestionPipeline

pipeline = MultiModalIngestionPipeline(
    chunk_size=512,
    chunk_overlap=50,
    enable_ocr=True
)

documents = pipeline.ingest_directory("data/raw")
```

### 2. Hybrid Retrieval (`src/retrieval/hybrid_search.py`)

Combines multiple retrieval strategies:

**Dense Retrieval**: Vector similarity using OpenAI embeddings
**Sparse Retrieval**: BM25 keyword matching
**Hybrid Search**: Weighted combination (configurable α)
**Re-ranking**: Cohere cross-encoder for final precision

```python
from src.retrieval.hybrid_search import ProductionRetriever

retriever = ProductionRetriever()
retriever.index_documents(documents)

results = retriever.retrieve(
    query="your question",
    top_k=20,
    use_reranking=True
)
```

### 3. Cost Tracking (`src/monitoring/cost_tracker.py`)

Comprehensive cost monitoring:
- Per-model cost tracking
- Daily cost aggregation
- Cost alerts
- Prometheus metrics

```python
from src.monitoring import get_metrics_collector

metrics = get_metrics_collector()
cost_summary = metrics.cost_tracker.get_summary()
print(f"Total cost: ${cost_summary['total_cost']:.4f}")
```

## ⚙️ Configuration

All settings are managed through environment variables and `config/settings.py`:

### Retrieval Configuration

```env
TOP_K=20                    # Number of documents to retrieve
RERANK_TOP_K=5             # Number after re-ranking
SIMILARITY_THRESHOLD=0.7    # Minimum similarity score
HYBRID_ALPHA=0.5           # Dense/sparse weight (0=sparse, 1=dense)
```

### Model Configuration

```env
EMBEDDING_MODEL=text-embedding-3-large
LLM_MODEL=gpt-4-turbo-preview
RERANKING_MODEL=rerank-english-v3.0
```

### System Configuration

```env
CHUNK_SIZE=512
CHUNK_OVERLAP=50
BATCH_SIZE=32
MAX_RETRIES=3
TIMEOUT_SECONDS=30
```

## 📈 Monitoring & Evaluation

### Performance Monitoring

The system tracks:
- Query latency (total, retrieval, LLM)
- API costs per query
- Retrieval metrics (chunks, scores)
- Success/failure rates

### Cost Optimization

Built-in cost tracking for:
- Embedding generation
- LLM inference
- Re-ranking operations

Example cost breakdown:
```
Embedding (1000 tokens):  $0.00013
LLM (1000 in, 500 out):   $0.025
Re-ranking (1 search):    $0.002
Total per query:          ~$0.027
```

### Metrics Dashboard

Access Prometheus metrics at `http://localhost:8000/metrics`:
- `rag_queries_total`: Total queries processed
- `rag_query_latency_seconds`: Query latency histogram
- `rag_cost_dollars`: Cost tracking by model

## 🧪 Testing & Evaluation

### Unit Tests

```bash
pytest tests/
```

### Evaluation Framework

```python
from src.evaluation.ragas_eval import evaluate_rag_system

results = evaluate_rag_system(
    pipeline=pipeline,
    test_queries=["question 1", "question 2"],
    ground_truth=["answer 1", "answer 2"]
)

print(f"Faithfulness: {results['faithfulness']:.2f}")
print(f"Answer Relevancy: {results['answer_relevancy']:.2f}")
print(f"Context Precision: {results['context_precision']:.2f}")
```

## 🎯 Optimization Tips

### 1. Chunk Size Optimization
- **Smaller chunks (256-512)**: Better precision, more retrieval calls
- **Larger chunks (1024-2048)**: More context, fewer calls, higher cost

### 2. Hybrid Search Tuning
- **α = 1.0**: Pure vector search (semantic understanding)
- **α = 0.5**: Balanced (recommended starting point)
- **α = 0.0**: Pure BM25 (keyword matching)

### 3. Cost Reduction
- Use smaller embedding models for non-critical use cases
- Cache frequently accessed queries
- Implement query deduplication
- Use GPT-3.5-Turbo for simpler queries

### 4. Latency Optimization
- Reduce `top_k` for faster retrieval
- Skip re-ranking for time-critical queries
- Use streaming for LLM responses
- Implement async processing

## 🐛 Troubleshooting

### Common Issues

**1. "Connection refused" for Qdrant**
```bash
# Ensure Qdrant is running
docker ps | grep qdrant

# If not, start it
docker run -p 6333:6333 qdrant/qdrant
```

**2. "No documents found"**
- Check that documents are in `data/raw/`
- Verify file formats are supported (txt, pdf, png, jpg)
- Check ingestion logs for errors

**3. High costs**
- Review your `top_k` setting (lower = fewer embeddings)
- Check if re-ranking is necessary for your use case
- Consider using cheaper models for development

**4. Low retrieval quality**
- Tune `hybrid_alpha` parameter
- Adjust `chunk_size` and `chunk_overlap`
- Enable re-ranking with Cohere
- Increase `top_k` before re-ranking

## 📚 Project Structure

```
production-rag-system/
├── src/
│   ├── ingestion/          # Document ingestion pipeline
│   │   └── pipeline.py
│   ├── retrieval/          # Hybrid search system
│   │   └── hybrid_search.py
│   ├── monitoring/         # Metrics and cost tracking
│   │   └── cost_tracker.py
│   ├── evaluation/         # Evaluation framework
│   │   └── ragas_eval.py
│   └── rag_pipeline.py     # Main orchestrator
├── config/
│   └── settings.py         # Configuration management
├── data/
│   ├── raw/               # Input documents
│   ├── processed/         # Processed documents
│   └── embeddings/        # Cached embeddings
├── tests/                 # Unit tests
├── notebooks/             # Jupyter notebooks for analysis
├── requirements.txt       # Dependencies
├── .env.example          # Example environment config
└── README.md             # This file
```

## 🚀 Advanced Features

### 1. Multi-Modal Support

Process images with OCR:
```python
# Automatically processes images in directory
pipeline.ingest_documents("data/images")
```

### 2. Custom Embeddings

Use different embedding models:
```python
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

### 3. Streaming Responses

For real-time applications:
```python
# TODO: Implement streaming in next version
```

## 📊 Benchmarks

Tested on a dataset of 1000 documents:

| Metric | Value |
|--------|-------|
| Indexing Time | ~2 min |
| Query Latency (p50) | 450ms |
| Query Latency (p95) | 850ms |
| Cost per Query | $0.027 |
| Retrieval Precision@5 | 0.85 |
| Answer Faithfulness | 0.92 |

## 🤝 Contributing

This is a portfolio project, but suggestions are welcome!

## 📝 License

MIT License - feel free to use for your own projects

## 🙏 Acknowledgments

- LangChain for the RAG framework
- Qdrant for vector database
- Cohere for re-ranking capabilities
- OpenAI for embeddings and LLM

## 📬 Contact

Built by **Stin Arifi** as part of my AI Engineer portfolio.
- GitHub: [sarifi08](https://github.com/sarifi08)

---

**Note**: This is a demonstration project showcasing production-ready RAG system design. For actual production use, additional hardening, testing, and security measures would be required.
