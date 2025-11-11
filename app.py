import streamlit as st
from streamlit_chat import message
import json
import urllib.parse
from mega_rag import answer_question_dynamic, _indexed_urls  # Import your backend and indexed URL tracker

# =========================================================
# ⚙️ CONFIG
# =========================================================
CHAT_HISTORY_KEY = "messages"
SOURCES_KEY = "sources"
INPUT_KEY = "user_input_key"
URL_PARAM_KEY = "history"

st.set_page_config(
    page_title="💊 Mega We Care Chatbot",
    page_icon="💊",
    layout="wide"
)

# =========================================================
# 🎨 Custom CSS
# =========================================================
st.markdown("""
<style>
.chat-container {
    max-width: 800px;
    margin: auto;
    background-color: #f8f9fa;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 5px 15px rgba(0,0,0,0.1);
}
.messages {
    max-height: 500px;
    overflow-y: auto;
    padding-right: 10px;
}
.stTextInput>div>div>input {
    border-radius: 10px;
    border: 1px solid #ced4da;
    padding: 12px;
}
.stButton>button {
    border-radius: 10px;
    background-color: #007bff;
    color: white;
    padding: 10px 20px;
    margin: 5px;
}
.sources-box {
    margin-top: 15px;
    padding: 10px;
    border-radius: 8px;
    background-color: #e9ecef;
    font-size: 0.85em;
    color: #495057;
}
.sources-box a {
    color: #007bff;
    text-decoration: none;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 🧠 URL History Persistence
# =========================================================
def save_history_to_url():
    if st.session_state[CHAT_HISTORY_KEY]:
        simple_history = [
            {"r": msg["role"][0], "c": msg["content"]}
            for msg in st.session_state[CHAT_HISTORY_KEY]
        ]
        history_json = json.dumps(simple_history, separators=(",", ":"))
        st.query_params[URL_PARAM_KEY] = urllib.parse.quote(history_json)
    elif URL_PARAM_KEY in st.query_params:
        del st.query_params[URL_PARAM_KEY]


def load_history_from_url():
    if URL_PARAM_KEY in st.query_params:
        try:
            encoded = st.query_params[URL_PARAM_KEY]
            encoded = encoded[0] if isinstance(encoded, list) else encoded
            history_json = urllib.parse.unquote(encoded)
            simple_history = json.loads(history_json)
            return [
                {"role": "user" if m["r"] == "u" else "bot", "content": m["c"]}
                for m in simple_history
            ]
        except Exception:
            return []
    return []


# =========================================================
# 🧱 Initialize Session
# =========================================================
if CHAT_HISTORY_KEY not in st.session_state:
    st.session_state[CHAT_HISTORY_KEY] = load_history_from_url()

if SOURCES_KEY not in st.session_state:
    st.session_state[SOURCES_KEY] = []

if "_indexed_urls" not in st.session_state:
    st.session_state["_indexed_urls"] = set()
    # initialize from backend tracker
    _indexed_urls.update(st.session_state["_indexed_urls"])


# =========================================================
# 🧩 Clear Chat
# =========================================================
def clear_chat():
    st.session_state[CHAT_HISTORY_KEY] = []
    st.session_state[SOURCES_KEY] = []
    st.session_state["_indexed_urls"] = set()
    _indexed_urls.clear()
    if URL_PARAM_KEY in st.query_params:
        del st.query_params[URL_PARAM_KEY]


# =========================================================
# 🤖 Submit Handler
# =========================================================
def handle_submit():
    user_query = st.session_state[INPUT_KEY]
    if not user_query:
        return

    # Store user message
    st.session_state[CHAT_HISTORY_KEY].append({"role": "user", "content": user_query})
    st.session_state[SOURCES_KEY] = []
    st.session_state[INPUT_KEY] = ""

    # --- UI placeholders for progress ---
    status_placeholder = st.empty()
    progress_bar = st.progress(0)
    status_placeholder.info("🔍 Searching relevant information...")

    # --- Define callback for backend progress ---
    def progress_callback(done, total, url=None):
        pct = int((done / total) * 100)
        msg = f"📄 Indexing pages: {done}/{total}"
        if url:
            msg += f" → {url.split('//')[-1][:50]}"
        progress_bar.progress(pct, text=msg)

    # --- Attach progress callback globally ---
    import mega_rag
    mega_rag._streamlit_progress_cb = progress_callback

    # --- Generate Answer ---
    try:
        status_placeholder.info("🧠 Generating AI answer...")
        answer_text, sources = answer_question_dynamic(user_query)
        # update session _indexed_urls from backend
        st.session_state["_indexed_urls"] = _indexed_urls
    except Exception as e:
        answer_text = f"⚠️ Error: {e}"
        sources = []

    # --- Cleanup ---
    progress_bar.empty()
    status_placeholder.empty()
    mega_rag._streamlit_progress_cb = None

    # --- Save bot response ---
    st.session_state[CHAT_HISTORY_KEY].append({"role": "bot", "content": answer_text})
    st.session_state[SOURCES_KEY] = sources

    save_history_to_url()


# =========================================================
# 🖥️ Main Layout
# =========================================================
st.title("💊 Mega We Care Chatbot")
col1, col2 = st.columns([0.8, 0.2])
with col2:
    st.button("🧹 Clear Chat", on_click=clear_chat)
st.markdown("---")

# Chat Container
st.markdown('<div class="chat-container"><div class="messages">', unsafe_allow_html=True)

# Display messages
for i, msg in enumerate(st.session_state[CHAT_HISTORY_KEY]):
    message(msg["content"], is_user=(msg["role"] == "user"), key=f"{msg['role']}_{i}")

# Display sources (if available)
if st.session_state[SOURCES_KEY]:
    source_html = "<strong>Sources:</strong><ul>"
    for s in st.session_state[SOURCES_KEY]:
        source_html += f'<li><a href="{s}" target="_blank">{s}</a></li>'
    source_html += "</ul>"
    st.markdown(f'<div class="sources-box">{source_html}</div>', unsafe_allow_html=True)

st.markdown("</div></div>", unsafe_allow_html=True)

# --- Input box ---
st.text_input(
    "Ask me about Mega We Care products or health info...",
    key=INPUT_KEY,
    on_change=handle_submit,
    placeholder="e.g., What are the benefits of Mega We Care Fish Oil?"
)
