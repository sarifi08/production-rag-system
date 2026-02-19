"""
Example Usage Script - Demonstrates the complete RAG pipeline.

Run this after setting up your environment and API keys.
"""
from pathlib import Path
from src.rag_pipeline import ProductionRAGPipeline
from config import get_settings
import json


def create_sample_documents():
    """Create sample documents for testing."""
    data_dir = Path("data/raw")
    data_dir.mkdir(exist_ok=True, parents=True)
    
    # Sample document 1: AI Overview
    doc1 = """
    Artificial Intelligence: An Overview
    
    Artificial Intelligence (AI) refers to the simulation of human intelligence in machines 
    that are programmed to think and learn like humans. The field of AI research includes 
    several sub-disciplines such as machine learning, natural language processing, computer 
    vision, and robotics.
    
    Machine Learning is a subset of AI that enables systems to learn and improve from 
    experience without being explicitly programmed. Deep Learning, a subset of machine 
    learning, uses neural networks with multiple layers to progressively extract higher-level 
    features from raw input.
    
    Key Applications:
    - Natural Language Processing: Understanding and generating human language
    - Computer Vision: Interpreting visual information from the world
    - Robotics: Creating intelligent machines that can interact with the physical world
    - Expert Systems: Systems that emulate human decision-making abilities
    
    The future of AI holds tremendous potential for transforming industries, from healthcare 
    to transportation to education.
    """
    
    # Sample document 2: RAG Systems
    doc2 = """
    Retrieval-Augmented Generation (RAG) Systems
    
    RAG is a technique that combines the power of large language models with the ability 
    to retrieve relevant information from external knowledge sources. This approach addresses 
    some key limitations of pure language models:
    
    1. Hallucination: LLMs can generate plausible-sounding but incorrect information. 
       RAG grounds responses in retrieved factual content.
    
    2. Knowledge Cutoff: LLMs are limited to their training data. RAG allows access to 
       up-to-date information.
    
    3. Domain Specificity: RAG enables specialization by retrieving from domain-specific 
       knowledge bases.
    
    Architecture:
    - Document Ingestion: Processing and chunking documents
    - Embedding: Converting text to vector representations
    - Vector Storage: Storing embeddings in a vector database
    - Retrieval: Finding relevant documents for queries
    - Generation: Using retrieved context to generate answers
    
    RAG systems are particularly valuable for enterprise applications where accurate, 
    verifiable information is critical.
    """
    
    # Sample document 3: Vector Databases
    doc3 = """
    Vector Databases for AI Applications
    
    Vector databases are specialized databases designed to store and query high-dimensional 
    vector embeddings efficiently. They are essential for modern AI applications, especially 
    those involving semantic search and RAG systems.
    
    Popular Vector Databases:
    - Qdrant: Open-source vector similarity search engine with an API-first approach
    - Pinecone: Fully managed vector database service
    - Weaviate: Open-source vector search engine with built-in vectorization
    - Milvus: Open-source vector database built for scalability
    
    Key Features:
    - Similarity Search: Finding vectors similar to a query vector using metrics like 
      cosine similarity, dot product, or Euclidean distance
    - Filtering: Combining vector search with metadata filtering
    - Scalability: Handling billions of vectors with low latency
    - Real-time Updates: Adding, updating, and deleting vectors on the fly
    
    Vector databases use algorithms like HNSW (Hierarchical Navigable Small World) and 
    IVF (Inverted File Index) to enable fast approximate nearest neighbor search.
    """
    
    # Write documents
    (data_dir / "ai_overview.txt").write_text(doc1)
    (data_dir / "rag_systems.txt").write_text(doc2)
    (data_dir / "vector_databases.txt").write_text(doc3)
    
    print("✅ Created 3 sample documents in data/raw/")


def main():
    """Main demonstration function."""
    print("=" * 60)
    print("🚀 Production RAG System - Demo")
    print("=" * 60)
    print()
    
    # Check settings
    try:
        settings = get_settings()
        print("✅ Configuration loaded successfully")
        print(f"   Embedding Model: {settings.embedding_model}")
        print(f"   LLM Model: {settings.llm_model}")
        print(f"   Vector DB: {settings.vector_db}")
        print()
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        print("Please set up your .env file with required API keys.")
        return
    
    # Create sample documents
    print("📄 Creating sample documents...")
    create_sample_documents()
    print()
    
    # Initialize pipeline
    print("🔧 Initializing RAG pipeline...")
    try:
        pipeline = ProductionRAGPipeline()
        print("✅ Pipeline initialized")
        print()
    except Exception as e:
        print(f"❌ Pipeline initialization failed: {e}")
        return
    
    # Ingest documents
    print("📥 Ingesting documents...")
    try:
        num_chunks = pipeline.ingest_documents("data/raw")
        print(f"✅ Ingested {num_chunks} document chunks")
        print()
    except Exception as e:
        print(f"❌ Ingestion failed: {e}")
        return
    
    # Test queries
    test_queries = [
        "What is Retrieval-Augmented Generation?",
        "What are the main applications of AI?",
        "Which vector databases are mentioned and what are their features?",
        "How does RAG address the hallucination problem in LLMs?"
    ]
    
    print("🔍 Running test queries...")
    print("-" * 60)
    
    results = []
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n[Query {i}] {query}")
        print()
        
        try:
            result = pipeline.query(
                question=query,
                top_k=20,
                use_reranking=True,
                return_sources=True
            )
            
            print(f"Answer: {result['answer']}")
            print()
            print(f"📊 Metrics:")
            print(f"   Latency: {result['latency_ms']:.0f}ms")
            print(f"   Cost: ${result['total_cost']:.4f}")
            print(f"   Sources: {result['num_sources']}")
            
            if result.get("sources"):
                print(f"\n📚 Top Sources:")
                for j, source in enumerate(result["sources"][:3], 1):
                    print(f"   {j}. {source['source']} (score: {source['score']:.2f})")
            
            results.append(result)
            
        except Exception as e:
            print(f"❌ Query failed: {e}")
        
        print("-" * 60)
    
    # System statistics
    print("\n📈 System Statistics")
    print("-" * 60)
    stats = pipeline.get_stats()
    print(json.dumps(stats, indent=2))
    print()
    
    # Summary
    print("=" * 60)
    print("✨ Demo Complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. Run the Streamlit dashboard: streamlit run dashboard.py")
    print("2. Add your own documents to data/raw/")
    print("3. Experiment with different settings in .env")
    print("4. Check out the evaluation framework in notebooks/")
    print()
    print("For production use:")
    print("- Set up proper monitoring with Prometheus/Grafana")
    print("- Implement caching for frequently asked queries")
    print("- Add user authentication and rate limiting")
    print("- Set up CI/CD for automated testing")


if __name__ == "__main__":
    main()
