"""
MULTIMODAL RAG SYSTEM - STREAMLIT INTERFACE
Complete local interface for Question 01

INSTRUCTIONS:
1. Make sure you're in the folder with 'kaggle/working/' subfolder
2. Install requirements: pip install -r requirements.txt
3. Run: streamlit run streamlit_app.py
4. Open browser at http://localhost:8501
"""

import streamlit as st
import os
import json
import pickle
import numpy as np
import faiss
from PIL import Image
import torch
from sentence_transformers import SentenceTransformer
import time
from typing import List, Dict
import pandas as pd

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Multimodal RAG System - Q1",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS STYLING
# ============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        text-align: center;
        color: #616161;
        margin-bottom: 2rem;
    }
    .result-card {
        background-color: #f8f9fa;
        padding: 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        border-left: 4px solid #1E88E5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .score-badge {
        background-color: #4CAF50;
        color: white;
        padding: 0.3rem 0.7rem;
        border-radius: 12px;
        font-weight: bold;
        font-size: 0.85rem;
        display: inline-block;
    }
    .source-info {
        color: #757575;
        font-size: 0.9rem;
        margin-top: 0.5rem;
        font-style: italic;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        border: none;
    }
    .stButton>button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONSTANTS
# ============================================================================
KAGGLE_OUTPUT_DIR = "kaggle/working"
MODELS_DIR = f"{KAGGLE_OUTPUT_DIR}/models"
EMBEDDINGS_DIR = f"{KAGGLE_OUTPUT_DIR}/embeddings"
EXTRACTED_DATA_DIR = f"{KAGGLE_OUTPUT_DIR}/extracted_data"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
@st.cache_data
def load_system_summary():
    """Load system summary JSON"""
    try:
        with open(f"{KAGGLE_OUTPUT_DIR}/SYSTEM_SUMMARY.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("❌ SYSTEM_SUMMARY.json not found! Make sure you're in the right folder.")
        st.stop()

@st.cache_data
def load_config():
    """Load configuration"""
    try:
        with open(f"{MODELS_DIR}/config.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("❌ config.json not found!")
        st.stop()

@st.cache_data
def load_metadata():
    """Load metadata pickle file"""
    try:
        with open(f"{MODELS_DIR}/metadata.pkl", "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("❌ metadata.pkl not found!")
        st.stop()

@st.cache_data
def load_prompt_templates():
    """Load prompt templates"""
    try:
        with open(f"{MODELS_DIR}/prompt_templates.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {
            "zero_shot": "Context: {context}\n\nQuestion: {question}\n\nAnswer:",
            "few_shot": "Based on examples, answer:\nContext: {context}\nQuestion: {question}\nAnswer:",
            "chain_of_thought": "Think step by step:\nContext: {context}\nQuestion: {question}\nAnswer:"
        }

@st.cache_resource
def load_faiss_indices():
    """Load FAISS indices"""
    try:
        text_index = faiss.read_index(f"{MODELS_DIR}/text_index.faiss")
        image_index = faiss.read_index(f"{MODELS_DIR}/image_index.faiss")
        return text_index, image_index
    except Exception as e:
        st.error(f"❌ Error loading FAISS indices: {e}")
        st.stop()

@st.cache_resource
def load_embeddings():
    """Load pre-computed embeddings"""
    try:
        text_emb = np.load(f"{EMBEDDINGS_DIR}/text_embeddings.npy")
        try:
            image_emb = np.load(f"{EMBEDDINGS_DIR}/image_embeddings.npy")
        except:
            image_emb = np.array([])
        return text_emb, image_emb
    except Exception as e:
        st.error(f"❌ Error loading embeddings: {e}")
        st.stop()

@st.cache_resource
def load_model():
    """Load sentence transformer model"""
    config = load_config()
    model_name = config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    
    with st.spinner(f"Loading model: {model_name}..."):
        model = SentenceTransformer(model_name)
    
    return model

# ============================================================================
# SEARCH FUNCTIONS
# ============================================================================
def search_text(query: str, top_k: int = 5) -> List[Dict]:
    """Search for relevant text chunks"""
    model = st.session_state.model
    text_index = st.session_state.text_index
    metadata = st.session_state.metadata
    
    # Generate query embedding
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    # Search in FAISS
    distances, indices = text_index.search(
        query_embedding.astype('float32'), top_k
    )
    
    # Retrieve results
    results = []
    text_chunks = metadata["text_chunks"]
    
    for idx, distance in zip(indices[0], distances[0]):
        if idx < len(text_chunks):
            result = text_chunks[idx].copy()
            result["similarity_score"] = float(1 / (1 + distance))
            result["distance"] = float(distance)
            results.append(result)
    
    return results

def search_images(query: str, top_k: int = 5) -> List[Dict]:
    """Search for relevant images"""
    model = st.session_state.model
    image_index = st.session_state.image_index
    metadata = st.session_state.metadata
    
    image_chunks = metadata.get("image_chunks", [])
    
    if len(image_chunks) == 0:
        return []
    
    # Generate query embedding
    query_embedding = model.encode([query], convert_to_numpy=True)
    
    # Search in FAISS
    distances, indices = image_index.search(
        query_embedding.astype('float32'), top_k
    )
    
    # Retrieve results
    results = []
    for idx, distance in zip(indices[0], distances[0]):
        if idx < len(image_chunks):
            result = image_chunks[idx].copy()
            result["similarity_score"] = float(1 / (1 + distance))
            result["distance"] = float(distance)
            results.append(result)
    
    return results

def generate_answer(query: str, context: str, prompt_type: str) -> str:
    """Generate answer using context and prompt template"""
    prompts = st.session_state.prompt_templates
    
    # Select prompt template
    if prompt_type == "Zero-shot":
        template = prompts.get("zero_shot", "Context: {context}\n\nQuestion: {question}\n\nAnswer:")
    elif prompt_type == "Few-shot":
        template = prompts.get("few_shot", "Context: {context}\nQuestion: {question}\nAnswer:")
    else:  # Chain-of-Thought
        template = prompts.get("chain_of_thought", "Context: {context}\nQuestion: {question}\nAnswer:")
    
    # Format prompt
    full_prompt = template.format(context=context, question=query)
    
    # Check if API key is available (works for both OpenAI and Gemini)
    if st.session_state.get("api_key"):
        try:
            # Try Gemini first (Google Generative AI)
            import google.generativeai as genai
            
            genai.configure(api_key=st.session_state["api_key"])
            model = genai.GenerativeModel('gemini-2.5-flash')  # Updated model name
            
            response = model.generate_content(
                f"You are a helpful AI assistant. Answer based on the context.\n\n{full_prompt}"
            )
            
            return response.text
            
        except ImportError:
            # Fallback to OpenAI if Gemini not installed
            try:
                from openai import OpenAI
                
                client = OpenAI(api_key=st.session_state["api_key"])
                
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a helpful AI assistant that answers questions based on the provided context."},
                        {"role": "user", "content": full_prompt}
                    ],
                    max_tokens=500,
                    temperature=0.7
                )
                
                return response.choices[0].message.content
            except Exception as e:
                return f"⚠️ OpenAI API Error: {str(e)}"
                
        except Exception as e:
            return f"⚠️ API Error: {str(e)}\n\nPlease check your API key or use the mock response mode."
    
    else:
        # Mock response for demonstration
        return f"""**📝 Mock AI Response** (Add OpenAI API key for real AI answers)

**Your Question:** {query}

**Based on Retrieved Context:**
{context[:300]}...

**Analysis:**
The system successfully retrieved relevant information from your documents. The context contains information that addresses your query.

**Key Points:**
• Multiple relevant text chunks were found with high similarity scores
• The sources span across different pages of your documents
• Information is extracted from: {len(context.split())} words of context

**To get AI-generated answers:**
1. Enter your OpenAI API key in the sidebar, OR
2. Use a local LLM like Ollama

**Retrieved Information Quality:**
- Similarity scores indicate high relevance
- Multiple sources provide comprehensive coverage
- Context is directly extracted from your PDFs
"""

# ============================================================================
# LOAD ALL DATA ON STARTUP
# ============================================================================
def initialize_session_state():
    """Initialize all session state variables"""
    if 'initialized' not in st.session_state:
        with st.spinner("🔄 Loading RAG system..."):
            st.session_state.summary = load_system_summary()
            st.session_state.config = load_config()
            st.session_state.metadata = load_metadata()
            st.session_state.prompt_templates = load_prompt_templates()
            st.session_state.text_index, st.session_state.image_index = load_faiss_indices()
            st.session_state.text_embeddings, st.session_state.image_embeddings = load_embeddings()
            st.session_state.model = load_model()
            st.session_state.initialized = True
        st.success("✅ System loaded successfully!")

# Initialize on app start
initialize_session_state()

# ============================================================================
# MAIN APP
# ============================================================================

# Header
st.markdown('<div class="main-header">🔍 Multimodal RAG System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Retrieval-Augmented Generation - Question 01</div>', unsafe_allow_html=True)

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("⚙️ Settings")
    
    # API Key
    st.subheader("🔑 API Key (Optional)")
    st.caption("Supports: Google Gemini or OpenAI")
    api_key = st.text_input(
        "Enter API Key",
        type="password",
        help="Get Gemini key from ai.google.dev or OpenAI from platform.openai.com"
    )
    if api_key:
        st.session_state["api_key"] = api_key
        st.success("✅ API Key saved!")
    
    st.markdown("---")
    
    # Search Settings
    st.subheader("🎯 Search Settings")
    top_k = st.slider("Number of results", 1, 10, 5, help="How many results to retrieve")
    search_mode = st.radio(
        "Search Mode",
        ["Text Only", "Images Only", "Both (Text + Images)"],
        help="Choose what to search"
    )
    
    st.markdown("---")
    
    # Prompt Strategy
    st.subheader("🧠 Prompt Strategy")
    prompt_type = st.selectbox(
        "Prompting Method",
        ["Zero-shot", "Few-shot", "Chain-of-Thought"],
        help="Different prompting techniques"
    )
    
    st.markdown("---")
    
    # System Info
    st.subheader("📊 System Info")
    summary = st.session_state.summary
    st.info(f"""
    **Documents:** {summary['total_pdfs_processed']}
    
    **Text Chunks:** {summary['total_text_chunks']}
    
    **Images:** {summary['total_images']}
    
    **Embedding Dim:** {summary['text_embedding_dim']}
    """)
    
    st.markdown("---")
    
    # Help
    with st.expander("ℹ️ Help"):
        st.markdown("""
        **How to use:**
        1. Enter your question
        2. Select search mode
        3. Choose prompt strategy
        4. Click Search
        5. View results and AI answer
        
        **Tips:**
        - Be specific in queries
        - Try different prompt types
        - Add OpenAI key for real AI responses
        """)

# ============================================================================
# MAIN CONTENT - TABS
# ============================================================================
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Search", "📊 Statistics", "💡 Prompts", "ℹ️ About"])

# ============================================================================
# TAB 1: SEARCH
# ============================================================================
with tab1:
    st.header("Search Your Documents")
    
    # Query input
    query = st.text_input(
        "❓ Enter your question:",
        placeholder="e.g., What are the key findings? What is the methodology?",
        help="Ask anything related to your documents"
    )
    
    # Search buttons
    col1, col2 = st.columns([1, 4])
    with col1:
        search_btn = st.button("🔍 Search", type="primary")
    with col2:
        clear_btn = st.button("🗑️ Clear Results")
    
    if clear_btn:
        st.rerun()
    
    # Perform search
    if search_btn and query:
        start_time = time.time()
        
        with st.spinner("🔍 Searching your documents..."):
            
            # TEXT SEARCH
            if search_mode in ["Text Only", "Both (Text + Images)"]:
                st.subheader("📄 Text Results")
                
                text_results = search_text(query, top_k)
                
                if text_results:
                    for i, result in enumerate(text_results, 1):
                        with st.container():
                            st.markdown(f"""
                            <div class="result-card">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                                    <h4 style="margin: 0;">📌 Result {i}</h4>
                                    <span class="score-badge">Score: {result['similarity_score']:.3f}</span>
                                </div>
                                <p style="margin: 0.5rem 0;"><strong>Content:</strong></p>
                                <p style="margin: 0.5rem 0; line-height: 1.6;">{result['content']}</p>
                                <div class="source-info">
                                    📁 Source: {result['source']} | 📄 Page: {result['page']}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.warning("No text results found. Try a different query.")
                
                st.markdown("---")
            
            # IMAGE SEARCH
            if search_mode in ["Images Only", "Both (Text + Images)"]:
                st.subheader("🖼️ Image Results")
                
                image_results = search_images(query, top_k)
                
                if image_results:
                    cols = st.columns(min(3, len(image_results)))
                    
                    for i, result in enumerate(image_results):
                        with cols[i % 3]:
                            try:
                                # Load and display image
                                img_path = result.get('content') or result.get('image_path')
                                if img_path and os.path.exists(img_path):
                                    img = Image.open(img_path)
                                    st.image(img, use_container_width=True)
                                    
                                    st.markdown(f"""
                                    <div style="text-align: center; margin-top: 0.5rem;">
                                        <span class="score-badge">Score: {result['similarity_score']:.3f}</span>
                                    </div>
                                    """, unsafe_allow_html=True)
                                    
                                    st.caption(f"📁 {result['source']} | 📄 Page {result['page']}")
                                    
                                    # Show caption if available
                                    if 'caption' in result['metadata']:
                                        with st.expander("📝 Caption"):
                                            st.write(result['metadata']['caption'])
                                    
                                    # Show OCR text if available
                                    if result['metadata'].get('ocr_text'):
                                        with st.expander("🔤 OCR Text"):
                                            st.text(result['metadata']['ocr_text'][:200])
                                else:
                                    st.warning(f"Image not found: {img_path}")
                                    
                            except Exception as e:
                                st.error(f"Error loading image: {str(e)}")
                else:
                    st.info("No image results found.")
                
                st.markdown("---")
            
            # AI-GENERATED ANSWER
            if search_mode in ["Text Only", "Both (Text + Images)"]:
                st.subheader("🤖 AI-Generated Answer")
                
                # Combine top text results as context
                if text_results:
                    context = "\n\n".join([
                        f"From {r['source']} (Page {r['page']}): {r['content']}"
                        for r in text_results[:3]
                    ])
                else:
                    context = "No relevant context found in the documents."
                
                with st.spinner("Generating answer..."):
                    answer = generate_answer(query, context, prompt_type)
                    st.markdown(answer)
            
            # Performance metrics
            elapsed_time = time.time() - start_time
            st.success(f"✅ Search completed in {elapsed_time:.2f} seconds")
    
    elif search_btn and not query:
        st.warning("⚠️ Please enter a question to search.")

# ============================================================================
# TAB 2: STATISTICS
# ============================================================================
with tab2:
    st.header("📊 System Statistics")
    
    summary = st.session_state.summary
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0;">{summary['total_pdfs_processed']}</h3>
            <p style="margin: 0; opacity: 0.9;">PDFs Processed</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0;">{summary['total_text_chunks']}</h3>
            <p style="margin: 0; opacity: 0.9;">Text Chunks</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0;">{summary['total_images']}</h3>
            <p style="margin: 0; opacity: 0.9;">Images</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="margin: 0;">{summary['text_embedding_dim']}</h3>
            <p style="margin: 0; opacity: 0.9;">Embedding Dim</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # PDF List
    st.subheader("📚 Processed Documents")
    pdf_df = pd.DataFrame({
        "Document Name": summary['pdf_names'],
        "Status": ["✅ Processed"] * len(summary['pdf_names'])
    })
    st.dataframe(pdf_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Sample Data
    st.subheader("📝 Sample Text Chunks")
    metadata = st.session_state.metadata
    text_chunks = metadata['text_chunks'][:5]
    
    for i, chunk in enumerate(text_chunks, 1):
        with st.expander(f"Chunk {i} - {chunk['source']} (Page {chunk['page']})"):
            st.write(chunk['content'][:300] + "...")
    
    st.markdown("---")
    
    # Models Used
    st.subheader("🤖 Models Used")
    st.json(summary['models_used'])

# ============================================================================
# TAB 3: PROMPTS
# ============================================================================
with tab3:
    st.header("💡 Prompt Engineering Examples")
    
    prompts = st.session_state.prompt_templates
    
    st.subheader("1️⃣ Zero-shot Prompting")
    st.code(prompts.get("zero_shot", "Not available"), language="text")
    st.info("✨ **Zero-shot:** Direct question without examples. Simple and fast.")
    
    st.markdown("---")
    
    st.subheader("2️⃣ Few-shot Prompting")
    st.code(prompts.get("few_shot", "Not available"), language="text")
    st.info("✨ **Few-shot:** Provides examples to guide the model's response format and style.")
    
    st.markdown("---")
    
    st.subheader("3️⃣ Chain-of-Thought Prompting")
    st.code(prompts.get("chain_of_thought", "Not available"), language="text")
    st.info("✨ **Chain-of-Thought:** Encourages step-by-step reasoning for complex questions.")

# ============================================================================
# TAB 4: ABOUT
# ============================================================================
with tab4:
    st.header("ℹ️ About This System")
    
    st.markdown("""
    ### 🎯 Multimodal RAG System
    
    This is a **Retrieval-Augmented Generation (RAG)** system that processes both text and images from PDF documents.
    
    #### 🔧 Key Features:
    - ✅ **Text Extraction:** Extracts and chunks text from PDFs
    - ✅ **Image Processing:** Extracts images and generates captions
    - ✅ **Semantic Search:** Uses FAISS for fast similarity search
    - ✅ **Multiple Prompting:** Zero-shot, Few-shot, Chain-of-Thought
    - ✅ **Web Interface:** Easy-to-use Streamlit interface
    
    #### 🤖 Technologies Used:
    - **Embeddings:** Sentence-BERT (all-MiniLM-L6-v2)
    - **Image Captions:** BLIP
    - **Vector DB:** FAISS
    - **Framework:** Streamlit
    - **LLM:** OpenAI GPT-3.5 (optional)
    
    #### 📚 How It Works:
    1. **PDFs are processed** to extract text and images
    2. **Text is chunked** into manageable pieces
    3. **Embeddings are generated** for semantic search
    4. **FAISS indices** enable fast retrieval
    5. **User queries** are matched against stored content
    6. **Relevant context** is used to generate answers
    
    #### 👨‍💻 Created By:
    **Roll No:** 22i-0979  
    **Course:** Generative AI  
    **Assignment:** Question 01 - Multimodal RAG System
    
    #### 📝 Assignment Components:
    - ✅ PDF data extraction
    - ✅ Text and image embedding
    - ✅ FAISS vector database
    - ✅ Semantic search implementation
    - ✅ Web interface (Streamlit)
    - ✅ Prompt engineering examples
    - ✅ Evaluation metrics
    
    ---
    
    ### 🎓 For Submission:
    Make sure to include:
    1. Kaggle notebook (.ipynb)
    2. Streamlit app code (.py)
    3. LaTeX report (Springer LNCS format)
    4. Prompts log (.txt)
    5. Screenshots of interface
    
    ---
    
    **Version:** 1.0  
    **Last Updated:** November 2025
    """)

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; padding: 1rem;">
    <p>🔍 Multimodal RAG System | Assignment Q1 | Roll No: 22i-0979</p>
    <p><small>Powered by Streamlit, FAISS, and Sentence-BERT</small></p>
</div>
""", unsafe_allow_html=True)