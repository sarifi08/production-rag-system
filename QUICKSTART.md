# 🚀 Quick Start Guide

Get your Production RAG System running in 5 minutes!

## Prerequisites

- Python 3.10+
- Docker installed
- OpenAI API key

## Step-by-Step Setup

### 1. Environment Setup

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start Vector Database

```bash
# Start Qdrant with Docker
docker run -d -p 6333:6333 qdrant/qdrant

# Verify it's running
curl http://localhost:6333
```

### 3. Configure API Keys

```bash
# Copy example environment file
cp .env.example .env

# Edit .env and add your API key
# Minimum required:
# OPENAI_API_KEY=sk-...
```

### 4. Run the Example

```bash
# This will:
# - Create sample documents
# - Index them
# - Run test queries
# - Show results
python example.py
```

Expected output:
```
============================================================
🚀 Production RAG System - Demo
============================================================

✅ Configuration loaded successfully
   Embedding Model: text-embedding-3-large
   LLM Model: gpt-4-turbo-preview
   Vector DB: qdrant

📄 Creating sample documents...
✅ Created 3 sample documents in data/raw/

🔧 Initializing RAG pipeline...
✅ Pipeline initialized

📥 Ingesting documents...
✅ Ingested 15 document chunks

🔍 Running test queries...
------------------------------------------------------------

[Query 1] What is Retrieval-Augmented Generation?

Answer: Retrieval-Augmented Generation (RAG) is a technique...

📊 Metrics:
   Latency: 1250ms
   Cost: $0.0234
   Sources: 5
```

### 5. Launch Dashboard (Optional)

```bash
# Start Streamlit dashboard
streamlit run dashboard.py
```

Then open http://localhost:8501 in your browser.

## Common Issues

### Issue: "Connection refused" for Qdrant

**Solution:**
```bash
# Check if Qdrant is running
docker ps | grep qdrant

# If not running, start it
docker run -d -p 6333:6333 qdrant/qdrant
```

### Issue: "API key not found"

**Solution:**
```bash
# Make sure .env file exists and contains your key
cat .env | grep OPENAI_API_KEY

# If empty, edit .env and add:
# OPENAI_API_KEY=sk-your-actual-key-here
```

### Issue: ModuleNotFoundError

**Solution:**
```bash
# Make sure you're in the virtual environment
which python  # Should point to venv/bin/python

# Reinstall dependencies
pip install -r requirements.txt
```

## Next Steps

1. **Add Your Documents**: Place your files in `data/raw/`
2. **Customize Settings**: Edit `.env` to adjust parameters
3. **Run Evaluation**: Test system quality with `src/evaluation/ragas_eval.py`
4. **Explore Code**: Read the well-documented source in `src/`

## Project Structure

```
production-rag-system/
├── src/                    # Core system code
│   ├── ingestion/         # Document processing
│   ├── retrieval/         # Hybrid search
│   ├── monitoring/        # Cost & performance tracking
│   ├── evaluation/        # Quality metrics
│   └── rag_pipeline.py    # Main orchestrator
├── config/                # Configuration management
├── data/                  # Your documents
├── example.py            # Demo script (START HERE)
├── dashboard.py          # Streamlit UI
└── README.md            # Full documentation
```

## Testing Your Setup

```python
from src.rag_pipeline import ProductionRAGPipeline

# Initialize
pipeline = ProductionRAGPipeline()

# Quick test (using example documents)
result = pipeline.query("What is RAG?")
print(result["answer"])
```

## Customization Examples

### Change Embedding Model
```env
# In .env file
EMBEDDING_MODEL=text-embedding-ada-002  # Cheaper option
```

### Adjust Retrieval Settings
```env
TOP_K=10              # Retrieve fewer documents
HYBRID_ALPHA=1.0      # Use only dense search
```

### Use Different LLM
```env
LLM_MODEL=gpt-3.5-turbo  # Faster, cheaper
```

## Performance Tips

1. **Start Small**: Test with a few documents first
2. **Monitor Costs**: Check dashboard regularly
3. **Tune Parameters**: Adjust TOP_K and HYBRID_ALPHA for your use case
4. **Cache Queries**: Implement query caching for production

## Getting Help

- Check the full [README.md](README.md) for detailed documentation
- Review code comments - everything is well-documented
- Open an issue if you find bugs

## Success Checklist

- [ ] Virtual environment activated
- [ ] Dependencies installed
- [ ] Qdrant running on port 6333
- [ ] API keys in .env file
- [ ] example.py runs successfully
- [ ] Dashboard launches without errors

If all checked ✅ - you're ready to build!

---

**Time to complete**: ~5 minutes  
**Support**: See README.md for troubleshooting
