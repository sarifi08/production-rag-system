"""
Streamlit Dashboard for RAG System Monitoring.
Run with: streamlit run dashboard.py
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path

from src.rag_pipeline import ProductionRAGPipeline
from src.monitoring import get_metrics_collector


# Page config
st.set_page_config(
    page_title="Production RAG Dashboard",
    page_icon="🚀",
    layout="wide"
)

# Initialize session state
if "pipeline" not in st.session_state:
    try:
        st.session_state.pipeline = ProductionRAGPipeline()
        st.session_state.initialized = True
    except Exception as e:
        st.session_state.initialized = False
        st.session_state.error = str(e)

# Sidebar
st.sidebar.title("🚀 Production RAG System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Dashboard", "🔍 Query Interface", "📁 Document Management", "⚙️ Settings"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
if st.session_state.get("initialized", False):
    st.sidebar.success("✅ System Online")
else:
    st.sidebar.error("❌ System Offline")
    if "error" in st.session_state:
        st.sidebar.error(st.session_state.error)


# === DASHBOARD PAGE ===
if page == "📊 Dashboard":
    st.title("📊 RAG System Dashboard")
    
    if not st.session_state.get("initialized", False):
        st.error("System not initialized. Please check configuration.")
        st.stop()
    
    # Get stats
    pipeline = st.session_state.pipeline
    stats = pipeline.get_stats()
    metrics_collector = get_metrics_collector()
    
    # Key metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Cost",
            f"${stats['costs']['total_cost']:.4f}",
            delta=None
        )
    
    with col2:
        st.metric(
            "Daily Cost",
            f"${stats['costs']['daily_cost']:.4f}",
            delta=None
        )
    
    with col3:
        st.metric(
            "Queries Processed",
            "0",  # Would track in real system
            delta=None
        )
    
    with col4:
        st.metric(
            "Avg Latency",
            "450ms",  # Would track in real system
            delta=None
        )
    
    st.markdown("---")
    
    # Cost breakdown
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💰 Cost by Model")
        cost_by_model = stats['costs']['cost_by_model']
        if cost_by_model:
            df_costs = pd.DataFrame([
                {"Model": k, "Cost ($)": v}
                for k, v in cost_by_model.items()
            ])
            
            fig = px.bar(
                df_costs,
                x="Model",
                y="Cost ($)",
                title="API Costs by Model"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No cost data yet. Run some queries!")
    
    with col2:
        st.subheader("⚡ Query Performance")
        # Dummy data for demonstration
        perf_data = pd.DataFrame({
            'Time': pd.date_range(start='today', periods=24, freq='h'),
            'Latency (ms)': [400 + i*10 for i in range(24)],
            'Queries': [5 + i for i in range(24)]
        })
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=perf_data['Time'],
            y=perf_data['Latency (ms)'],
            mode='lines+markers',
            name='Latency'
        ))
        fig.update_layout(
            title="Query Latency Over Time",
            xaxis_title="Time",
            yaxis_title="Latency (ms)"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # System configuration
    st.subheader("⚙️ System Configuration")
    config_data = stats['settings']
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(f"**Embedding Model**\n{config_data['embedding_model']}")
    with col2:
        st.info(f"**LLM Model**\n{config_data['llm_model']}")
    with col3:
        st.info(f"**Top K**\n{config_data['top_k']}")


# === QUERY INTERFACE PAGE ===
elif page == "🔍 Query Interface":
    st.title("🔍 Query Interface")
    
    if not st.session_state.get("initialized", False):
        st.error("System not initialized. Please check configuration.")
        st.stop()
    
    pipeline = st.session_state.pipeline
    
    # Query input
    st.markdown("### Ask a Question")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_area(
            "Your question:",
            height=100,
            placeholder="What is the main topic discussed in the documents?"
        )
    
    with col2:
        st.markdown("#### Options")
        use_reranking = st.checkbox("Use Re-ranking", value=True)
        top_k = st.slider("Top K", 1, 50, 20)
        show_sources = st.checkbox("Show Sources", value=True)
    
    if st.button("🚀 Submit Query", type="primary"):
        if not query:
            st.warning("Please enter a question.")
        else:
            with st.spinner("Processing query..."):
                try:
                    result = pipeline.query(
                        question=query,
                        top_k=top_k,
                        use_reranking=use_reranking,
                        return_sources=show_sources
                    )
                    
                    # Display answer
                    st.markdown("### 💡 Answer")
                    st.success(result["answer"])
                    
                    # Display metadata
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Latency", f"{result['latency_ms']:.0f}ms")
                    with col2:
                        st.metric("Cost", f"${result['total_cost']:.4f}")
                    with col3:
                        st.metric("Sources Used", result['num_sources'])
                    
                    # Display sources
                    if show_sources and "sources" in result:
                        st.markdown("### 📚 Sources")
                        for i, source in enumerate(result["sources"], 1):
                            with st.expander(
                                f"Source {i} - {source['source']} "
                                f"(score: {source['score']:.2f})"
                            ):
                                st.text(source["content"])
                
                except Exception as e:
                    st.error(f"Query failed: {str(e)}")
    
    # Query history
    st.markdown("---")
    st.markdown("### 📜 Recent Queries")
    st.info("Query history feature coming soon!")


# === DOCUMENT MANAGEMENT PAGE ===
elif page == "📁 Document Management":
    st.title("📁 Document Management")
    
    if not st.session_state.get("initialized", False):
        st.error("System not initialized. Please check configuration.")
        st.stop()
    
    pipeline = st.session_state.pipeline
    
    # Upload section
    st.markdown("### Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        accept_multiple_files=True,
        type=["txt", "pdf", "png", "jpg"]
    )
    
    if uploaded_files:
        st.info(f"Selected {len(uploaded_files)} file(s)")
        
        if st.button("📥 Upload and Index"):
            with st.spinner("Processing documents..."):
                try:
                    # Save uploaded files
                    upload_dir = Path("data/raw")
                    upload_dir.mkdir(exist_ok=True, parents=True)
                    
                    for file in uploaded_files:
                        file_path = upload_dir / file.name
                        with open(file_path, "wb") as f:
                            f.write(file.read())
                    
                    # Ingest documents
                    num_chunks = pipeline.ingest_documents(str(upload_dir))
                    
                    st.success(f"✅ Indexed {num_chunks} document chunks!")
                
                except Exception as e:
                    st.error(f"Upload failed: {str(e)}")
    
    st.markdown("---")
    
    # Indexed documents
    st.markdown("### 📚 Indexed Documents")
    
    data_dir = Path("data/raw")
    if data_dir.exists():
        files = list(data_dir.glob("*"))
        if files:
            df_files = pd.DataFrame([
                {
                    "Filename": f.name,
                    "Type": f.suffix,
                    "Size": f"{f.stat().st_size / 1024:.1f} KB"
                }
                for f in files
            ])
            st.dataframe(df_files, use_container_width=True)
        else:
            st.info("No documents indexed yet. Upload some documents to get started!")
    else:
        st.info("No documents directory found.")


# === SETTINGS PAGE ===
elif page == "⚙️ Settings":
    st.title("⚙️ System Settings")
    
    st.markdown("### Configuration")
    
    if st.session_state.get("initialized", False):
        pipeline = st.session_state.pipeline
        settings = pipeline.settings
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Model Settings")
            st.text_input("Embedding Model", value=settings.embedding_model, disabled=True)
            st.text_input("LLM Model", value=settings.llm_model, disabled=True)
            st.text_input("Reranking Model", value=settings.reranking_model, disabled=True)
        
        with col2:
            st.markdown("#### Retrieval Settings")
            st.number_input("Top K", value=settings.top_k, disabled=True)
            st.number_input("Rerank Top K", value=settings.rerank_top_k, disabled=True)
            st.slider("Hybrid Alpha", 0.0, 1.0, float(settings.hybrid_alpha), disabled=True)
        
        st.markdown("#### System Settings")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.number_input("Chunk Size", value=settings.chunk_size, disabled=True)
        with col2:
            st.number_input("Chunk Overlap", value=settings.chunk_overlap, disabled=True)
        with col3:
            st.number_input("Batch Size", value=settings.batch_size, disabled=True)
        
        st.info("💡 To change settings, edit the `.env` file and restart the dashboard.")
    
    else:
        st.error("System not initialized. Cannot load settings.")
    
    st.markdown("---")
    
    # Danger zone
    st.markdown("### ⚠️ Danger Zone")
    if st.button("🗑️ Clear All Data", type="secondary"):
        st.warning("This action cannot be undone!")
        if st.button("Confirm Delete"):
            st.error("Data clearing not implemented in demo")


# Footer
st.markdown("---")
st.markdown(
    "**Production RAG System** | Built for Portfolio | "
    "[GitHub](https://github.com/your-repo) | "
    "[LinkedIn](https://linkedin.com/in/your-profile)"
)
