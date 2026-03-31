import streamlit as st
import os
import tempfile
from rag_engine import VectorStore, chunk_text, load_text_file, load_pdf_file, rag_chat

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
  }

  .stApp {
    background: #0d0d0d;
    color: #e8e6df;
  }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #111111;
    border-right: 1px solid #2a2a2a;
  }

  /* Chat messages */
  .user-bubble {
    background: #1a1a2e;
    border: 1px solid #2d2d5e;
    border-radius: 12px 12px 2px 12px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #c8c6e8;
    font-size: 15px;
    line-height: 1.6;
    max-width: 85%;
    margin-left: auto;
  }

  .bot-bubble {
    background: #111a11;
    border: 1px solid #1e3a1e;
    border-radius: 12px 12px 12px 2px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #c8e8c6;
    font-size: 15px;
    line-height: 1.6;
    max-width: 92%;
  }

  .source-tag {
    display: inline-block;
    background: #1c2b1c;
    border: 1px solid #2d4a2d;
    color: #7ab87a;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 4px;
    margin: 4px 4px 0 0;
  }

  .sources-row {
    margin-top: 8px;
    padding-top: 6px;
    border-top: 1px solid #1e3a1e;
  }

  .header-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #556655;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 4px;
  }

  /* Input box */
  .stTextInput input, .stChatInput textarea {
    background: #161616 !important;
    border: 1px solid #2a2a2a !important;
    color: #e8e6df !important;
    border-radius: 8px !important;
  }

  .stTextInput input:focus, .stChatInput textarea:focus {
    border-color: #3d7a3d !important;
    box-shadow: 0 0 0 2px rgba(61,122,61,0.2) !important;
  }

  /* Buttons */
  .stButton button {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    color: #c0c0b8 !important;
    border-radius: 6px !important;
    transition: all 0.15s ease !important;
  }
  .stButton button:hover {
    border-color: #3d7a3d !important;
    color: #7ab87a !important;
  }

  /* File uploader */
  [data-testid="stFileUploader"] {
    background: #111111;
    border: 1px dashed #2a2a2a;
    border-radius: 8px;
  }

  /* Scrollable chat area */
  .chat-container {
    height: calc(100vh - 260px);
    overflow-y: auto;
    padding: 8px 4px;
  }

  /* Metrics */
  [data-testid="metric-container"] {
    background: #111111;
    border: 1px solid #222222;
    border-radius: 8px;
    padding: 12px !important;
  }

  /* Divider */
  hr { border-color: #222 !important; }

  /* Success/info colors */
  .stSuccess { background: #0d1f0d !important; border-color: #1e3a1e !important; }
  .stInfo    { background: #0d1020 !important; border-color: #1a2040 !important; }

  h1 { font-weight: 300 !important; letter-spacing: -0.02em; }
  h2, h3 { font-weight: 400 !important; }

  .chunk-count {
    font-family: 'IBM Plex Mono', monospace;
    color: #7ab87a;
    font-size: 13px;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "docs_loaded" not in st.session_state:
    st.session_state.docs_loaded = []
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = ""

vs = st.session_state.vector_store

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        placeholder="sk-...",
        help="Get your key at console.groq.com"
    )
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key
        # re-init client in engine
        import rag_engine
        os.environ["GROQ_API_KEY"] = api_key

    st.divider()

    st.markdown("### 📁 Upload Documents")
    st.caption("Supported: .txt, .pdf, .md")

    uploaded_files = st.file_uploader(
        "Drop files here",
        type=["txt", "pdf", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.docs_loaded:
                with st.spinner(f"Processing {uf.name}..."):
                    suffix = os.path.splitext(uf.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uf.read())
                        tmp_path = tmp.name

                    if suffix == ".pdf":
                        raw_text = load_pdf_file(tmp_path)
                    else:
                        raw_text = load_text_file(tmp_path)

                    if raw_text.startswith("Error:"):
                        st.error(raw_text)
                    else:
                        chunks = chunk_text(raw_text, chunk_size=500, overlap=80)
                        vs.add_documents(chunks, source=uf.name)
                        st.session_state.docs_loaded.append(uf.name)
                        os.unlink(tmp_path)

    if st.session_state.docs_loaded:
        st.divider()
        st.markdown("**Loaded documents:**")
        for doc in st.session_state.docs_loaded:
            st.markdown(f"✅ `{doc}`")
        total = len(vs.documents)
        st.markdown(f'<div class="chunk-count">📦 {total} chunks indexed</div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear all documents"):
            vs.clear()
            st.session_state.docs_loaded = []
            st.rerun()

    st.divider()

    st.markdown("### 🧠 System Prompt")
    st.session_state.system_prompt = st.text_area(
        "Customize bot behavior",
        value=st.session_state.system_prompt,
        placeholder="E.g. You are a helpful assistant for a software company...",
        height=100,
        label_visibility="collapsed"
    )

    st.divider()

    if st.button("🧹 Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("Built with GPT-4o-mini + RAG\nDeploy free on Streamlit Cloud")

# ─────────────────────────────────────────────
# Main chat area
# ─────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("# RAG Chatbot")
with col2:
    mode_label = "📚 RAG mode" if not vs.is_empty() else "💬 Chat mode"
    st.markdown(f"<br><span style='color:#7ab87a;font-family:monospace;font-size:13px'>{mode_label}</span>", unsafe_allow_html=True)

if vs.is_empty():
    st.info("👆 Upload documents in the sidebar to enable RAG. Without documents, this works as a regular GPT chatbot.")

st.divider()

# Display existing messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">👤 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        sources_html = ""
        if msg.get("sources"):
            tags = "".join(f'<span class="source-tag">📄 {s}</span>' for s in msg["sources"])
            sources_html = f'<div class="sources-row"><span style="color:#556655;font-size:11px">SOURCES: </span>{tags}</div>'
        st.markdown(
            f'<div class="bot-bubble">🤖 {msg["content"]}{sources_html}</div>',
            unsafe_allow_html=True
        )

# ─────────────────────────────────────────────
# Chat input
# ─────────────────────────────────────────────
if prompt := st.chat_input("Ask anything..."):
    if not os.getenv("GROQ_API_KEY"):
        st.error("⚠️ Please enter your OpenAI API key in the sidebar first.")
        st.stop()

    # Show user message immediately
    st.markdown(f'<div class="user-bubble">👤 {prompt}</div>', unsafe_allow_html=True)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Build history for GPT (exclude sources field)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
    ]

    # Stream bot response
    response_placeholder = st.empty()
    full_reply = ""
    final_sources = []

    with st.spinner(""):
        for token, sources in rag_chat(
            prompt, vs, history, st.session_state.system_prompt
        ):
            if token is None:
                final_sources = sources
                break
            full_reply += token
            response_placeholder.markdown(
                f'<div class="bot-bubble">🤖 {full_reply}▌</div>',
                unsafe_allow_html=True
            )

    # Final render with sources
    sources_html = ""
    if final_sources:
        tags = "".join(f'<span class="source-tag">📄 {s}</span>' for s in final_sources)
        sources_html = f'<div class="sources-row"><span style="color:#556655;font-size:11px">SOURCES: </span>{tags}</div>'

    response_placeholder.markdown(
        f'<div class="bot-bubble">🤖 {full_reply}{sources_html}</div>',
        unsafe_allow_html=True
    )

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_reply,
        "sources": final_sources
    })
