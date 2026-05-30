import streamlit as st
import json
import os
import tempfile
from typing import List
from dotenv import load_dotenv

# Core imports
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from groq import Groq

load_dotenv()

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    /* Global */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Background */
    .stApp {
        background-color: #0a0a0f;
        color: #e8e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #0f0f1a;
        border-right: 1px solid #1e1e30;
    }

    /* Title */
    .main-title {
        font-family: 'Space Mono', monospace;
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #7c6af7, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #6b6b8a;
        font-size: 0.9rem;
        margin-bottom: 2rem;
        font-family: 'Space Mono', monospace;
    }

    /* Chat messages */
    .chat-user {
        background: linear-gradient(135deg, #1e1e35, #252540);
        border: 1px solid #2e2e50;
        border-radius: 12px 12px 4px 12px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
        margin-left: 20%;
        color: #e8e8f0;
        font-size: 0.95rem;
    }

    .chat-assistant {
        background: linear-gradient(135deg, #131320, #1a1a2e);
        border: 1px solid #7c6af720;
        border-left: 3px solid #7c6af7;
        border-radius: 4px 12px 12px 12px;
        padding: 1rem 1.2rem;
        margin: 0.8rem 0;
        margin-right: 20%;
        color: #e8e8f0;
        font-size: 0.95rem;
        line-height: 1.6;
    }

    .chat-label-user {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #60a5fa;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.4rem;
    }

    .chat-label-assistant {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #7c6af7;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.4rem;
    }

    /* Source cards */
    .source-card {
        background: #0f0f1a;
        border: 1px solid #1e1e30;
        border-top: 2px solid #7c6af750;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.82rem;
        color: #9090b0;
        line-height: 1.5;
    }

    .source-label {
        font-family: 'Space Mono', monospace;
        font-size: 0.65rem;
        color: #7c6af7;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.3rem;
    }

    /* Status badges */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-family: 'Space Mono', monospace;
    }

    .badge-success {
        background: #0d2e1a;
        color: #4ade80;
        border: 1px solid #4ade8030;
    }

    .badge-processing {
        background: #1a1a0d;
        color: #facc15;
        border: 1px solid #facc1530;
    }

    /* Stats */
    .stat-box {
        background: #0f0f1a;
        border: 1px solid #1e1e30;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
    }

    .stat-number {
        font-family: 'Space Mono', monospace;
        font-size: 1.4rem;
        color: #7c6af7;
        font-weight: 700;
    }

    .stat-label {
        font-size: 0.75rem;
        color: #6b6b8a;
        margin-top: 0.2rem;
    }

    /* Input */
    .stTextInput > div > div > input {
        background-color: #0f0f1a !important;
        border: 1px solid #2e2e50 !important;
        color: #e8e8f0 !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #7c6af7, #60a5fa) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.8rem !important;
        padding: 0.5rem 1.5rem !important;
        transition: opacity 0.2s !important;
    }

    .stButton > button:hover {
        opacity: 0.85 !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #0f0f1a;
        border: 1px dashed #2e2e50;
        border-radius: 12px;
        padding: 1rem;
    }

    /* Divider */
    hr {
        border-color: #1e1e30 !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        background-color: #0f0f1a !important;
        border: 1px solid #1e1e30 !important;
        border-radius: 8px !important;
        color: #9090b0 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.8rem !important;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: #0a0a0f; }
    ::-webkit-scrollbar-thumb { background: #2e2e50; border-radius: 2px; }
</style>
""", unsafe_allow_html=True)


# ─── Session State ─────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats = {}


# ─── Helper Functions ──────────────────────────────────────────────────────────
def separate_content_types(chunk):
    content_data = {
        'text': chunk.text,
        'tables': [],
        'images': [],
        'types': ['text']
    }
    if hasattr(chunk, 'metadata') and hasattr(chunk.metadata, 'orig_elements'):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__
            if element_type == 'Table':
                content_data['types'].append('table')
                table_html = getattr(element.metadata, 'text_as_html', element.text)
                content_data['tables'].append(table_html)
            elif element_type == 'Image':
                if hasattr(element, 'metadata') and hasattr(element.metadata, 'image_base64'):
                    content_data['types'].append('image')
                    content_data['images'].append(element.metadata.image_base64)
    content_data['types'] = list(set(content_data['types']))
    return content_data


def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    prompt_text = f"""You are creating a searchable description for document content retrieval.

TEXT CONTENT:
{text}

"""
    if tables:
        prompt_text += "TABLES:\n"
        for i, table in enumerate(tables):
            prompt_text += f"Table {i+1}:\n{table}\n\n"

    prompt_text += """YOUR TASK:
Generate a comprehensive searchable description covering:
1. Key facts and data points from text and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams in images)
5. Alternative search terms users might use

SEARCHABLE DESCRIPTION:"""

    message_content = [{"type": "text", "text": prompt_text}]
    for image_base64 in images:
        message_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
        })

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": message_content}],
        max_tokens=512,
    )
    return response.choices[0].message.content


def process_pdf(file_path: str):
    """Full ingestion pipeline"""
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True
    )

    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500
    )

    langchain_documents = []
    image_count = 0
    table_count = 0

    progress = st.progress(0, text="Processing chunks...")
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        content_data = separate_content_types(chunk)
        image_count += len(content_data['images'])
        table_count += len(content_data['tables'])

        if content_data['tables'] or content_data['images']:
            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data['text'],
                    content_data['tables'],
                    content_data['images']
                )
            except Exception:
                enhanced_content = content_data['text']
        else:
            enhanced_content = content_data['text']

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps({
                    "raw_text": content_data['text'],
                    "tables_html": content_data['tables'],
                    "images_base64": content_data['images']
                })
            }
        )
        langchain_documents.append(doc)
        progress.progress((i + 1) / total, text=f"Processing chunk {i+1}/{total}...")

    progress.empty()

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(
        documents=langchain_documents,
        embedding=embedding_model,
        collection_metadata={"hnsw:space": "cosine"}
    )

    return vectorstore, {
        "chunks": len(chunks),
        "images": image_count,
        "tables": table_count,
        "elements": len(elements)
    }


def generate_answer(chunks, query, chat_history):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    # Build history context
    history_text = ""
    if chat_history:
        history_text = "CONVERSATION HISTORY:\n"
        for msg in chat_history[-4:]:  # last 4 exchanges
            history_text += f"User: {msg['user']}\nAssistant: {msg['assistant']}\n\n"

    prompt_text = f"""{history_text}Based on the following documents, answer this question: {query}

DOCUMENTS:
"""
    for i, chunk in enumerate(chunks):
        prompt_text += f"--- Document {i+1} ---\n"
        if "original_content" in chunk.metadata:
            original_data = json.loads(chunk.metadata["original_content"])
            raw_text = original_data.get("raw_text", "")
            if raw_text:
                prompt_text += f"TEXT:\n{raw_text}\n\n"
            tables_html = original_data.get("tables_html", [])
            if tables_html:
                prompt_text += "TABLES:\n"
                for j, table in enumerate(tables_html):
                    prompt_text += f"Table {j+1}:\n{table}\n\n"
        prompt_text += "\n"

    prompt_text += """Please provide a clear, comprehensive answer. If insufficient information, say so.

ANSWER:"""

    message_content = [{"type": "text", "text": prompt_text}]

    for chunk in chunks:
        if "original_content" in chunk.metadata:
            original_data = json.loads(chunk.metadata["original_content"])
            for image_base64 in original_data.get("images_base64", []):
                message_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                })

    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": message_content}],
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="main-title">🧠 RAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Multimodal Document QA</div>', unsafe_allow_html=True)

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        help="Upload a PDF document to analyze"
    )

    if uploaded_file and not st.session_state.pdf_processed:
        if st.button("⚡ Process PDF"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            with st.spinner("Partitioning document..."):
                try:
                    vectorstore, stats = process_pdf(tmp_path)
                    st.session_state.vectorstore = vectorstore
                    st.session_state.pdf_processed = True
                    st.session_state.pdf_stats = stats
                    st.session_state.chat_history = []
                    os.unlink(tmp_path)
                    st.success("✅ Ready!")
                except Exception as e:
                    st.error(f"❌ Error: {e}")

    if st.session_state.pdf_processed:
        st.markdown("---")
        stats = st.session_state.pdf_stats
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f'<div class="stat-box"><div class="stat-number">{stats.get("chunks", 0)}</div><div class="stat-label">Chunks</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="stat-box"><div class="stat-number">{stats.get("images", 0)}</div><div class="stat-label">Images</div></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            st.markdown(f'<div class="stat-box"><div class="stat-number">{stats.get("tables", 0)}</div><div class="stat-label">Tables</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="stat-box"><div class="stat-number">{stats.get("elements", 0)}</div><div class="stat-label">Elements</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()

        if st.button("📄 New PDF"):
            st.session_state.vectorstore = None
            st.session_state.pdf_processed = False
            st.session_state.chat_history = []
            st.session_state.pdf_stats = {}
            st.rerun()


# ─── Main Area ─────────────────────────────────────────────────────────────────
if not st.session_state.pdf_processed:
    # Welcome screen
    st.markdown('<div class="main-title">Multimodal RAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">// Upload a PDF to get started</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="stat-box" style="padding: 1.5rem; text-align:left;">
            <div style="font-size:1.5rem; margin-bottom:0.5rem;">📄</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.8rem; color:#7c6af7; margin-bottom:0.3rem;">TEXT</div>
            <div style="font-size:0.85rem; color:#9090b0;">Extracts and indexes all text content from your PDF</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="stat-box" style="padding: 1.5rem; text-align:left;">
            <div style="font-size:1.5rem; margin-bottom:0.5rem;">📊</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.8rem; color:#7c6af7; margin-bottom:0.3rem;">TABLES</div>
            <div style="font-size:0.85rem; color:#9090b0;">Parses HTML tables and makes data searchable</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="stat-box" style="padding: 1.5rem; text-align:left;">
            <div style="font-size:1.5rem; margin-bottom:0.5rem;">🖼️</div>
            <div style="font-family:'Space Mono',monospace; font-size:0.8rem; color:#7c6af7; margin-bottom:0.3rem;">IMAGES</div>
            <div style="font-size:0.85rem; color:#9090b0;">Vision AI analyzes charts and diagrams</div>
        </div>
        """, unsafe_allow_html=True)

else:
    # Chat interface
    st.markdown('<div class="main-title">Ask your PDF</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">// Multimodal RAG — text, tables & images</div>', unsafe_allow_html=True)

    # Chat history
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div style="text-align:center; padding: 3rem; color: #3a3a5c;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">💬</div>
                <div style="font-family:'Space Mono',monospace; font-size:0.8rem;">Ask anything about your document</div>
            </div>
            """, unsafe_allow_html=True)

        for msg in st.session_state.chat_history:
            # User message
            st.markdown(f"""
            <div class="chat-user">
                <div class="chat-label-user">You</div>
                {msg['user']}
            </div>
            """, unsafe_allow_html=True)

            # Assistant message
            st.markdown(f"""
            <div class="chat-assistant">
                <div class="chat-label-assistant">🧠 Assistant</div>
                {msg['assistant']}
            </div>
            """, unsafe_allow_html=True)

            # Sources
            if msg.get('sources'):
                with st.expander(f"📚 View {len(msg['sources'])} sources"):
                    for i, source in enumerate(msg['sources']):
                        st.markdown(f"""
                        <div class="source-card">
                            <div class="source-label">Source {i+1}</div>
                            {source[:300]}...
                        </div>
                        """, unsafe_allow_html=True)

    st.markdown("---")

    # Query input
    col1, col2 = st.columns([5, 1])
    with col1:
        query = st.text_input(
            "Ask a question",
            placeholder="What is the main contribution of this paper?",
            label_visibility="collapsed"
        )
    with col2:
        ask_btn = st.button("Ask →")

    if ask_btn and query:
        with st.spinner("Searching and generating answer..."):
            try:
                retriever = st.session_state.vectorstore.as_retriever(
                    search_kwargs={"k": 3}
                )
                retrieved_chunks = retriever.invoke(query)
                answer = generate_answer(
                    retrieved_chunks,
                    query,
                    st.session_state.chat_history
                )

                # Extract source previews
                sources = []
                for chunk in retrieved_chunks:
                    if "original_content" in chunk.metadata:
                        data = json.loads(chunk.metadata["original_content"])
                        sources.append(data.get("raw_text", "")[:300])

                st.session_state.chat_history.append({
                    "user": query,
                    "assistant": answer,
                    "sources": sources
                })
                st.rerun()

            except Exception as e:
                st.error(f"❌ Error: {e}")