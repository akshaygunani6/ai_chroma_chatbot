# streamlit_app.py
"""
Chat UI for the RAG engine in rag_core.py.

answer_question_dynamic() is a generator of text chunks, so it is piped straight
into st.write_stream() for token-by-token rendering. It also populates a `stats`
dict in place, which is what lets each answer show its provenance (route, timing,
sources) without parsing the answer text.

Run with:  streamlit run streamlit_app.py
NOT with:  python streamlit_app.py   (no ScriptRunContext; nothing renders)
"""
import time
from urllib.parse import urlparse

import streamlit as st

st.set_page_config(
    page_title="Research Assistant",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------
# Styling
# ---------------------------------------------------------------
st.markdown("""
<style>
  :root {
    --accent: #5b8def;
    --hairline: rgba(128,128,128,.18);
  }
  .block-container { padding-top: 2rem; padding-bottom: 6rem; max-width: 1060px; }

  /* ---------- Header ---------- */
  .app-header {
    display: flex; align-items: center; gap: .85rem;
    border-bottom: 1px solid var(--hairline);
    padding-bottom: 1rem; margin-bottom: 1.6rem;
  }
  .app-mark {
    width: 38px; height: 38px; flex: 0 0 38px; border-radius: 10px;
    background: linear-gradient(135deg, var(--accent), #8b5cf6);
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; color: #fff; font-weight: 700;
    box-shadow: 0 2px 10px rgba(91,141,239,.32);
  }
  .app-title { font-size: 1.32rem; font-weight: 650; letter-spacing: -.02em; margin: 0; line-height: 1.2; }
  .app-sub   { font-size: .84rem; opacity: .58; margin: .18rem 0 0; }

  /* ---------- Answer typography ---------- */
  .stChatMessage p, .stChatMessage li { line-height: 1.68; }
  .stChatMessage h1, .stChatMessage h2, .stChatMessage h3 {
    font-size: 1.02rem !important; font-weight: 650; letter-spacing: -.01em;
    margin: 1.25rem 0 .5rem !important; padding-bottom: .3rem;
    border-bottom: 1px solid var(--hairline);
  }
  .stChatMessage ol, .stChatMessage ul { margin: .4rem 0 .7rem; padding-left: 1.3rem; }
  .stChatMessage li { margin-bottom: .38rem; padding-left: .15rem; }
  .stChatMessage li::marker { color: var(--accent); font-weight: 600; }
  .stChatMessage strong { font-weight: 650; }

  /* Inline citation links produced by the sanitizer */
  .stChatMessage a { color: var(--accent); text-decoration: none; }
  .stChatMessage a:hover { text-decoration: underline; }
  .stChatMessage p a, .stChatMessage li a { font-size: .78em; opacity: .78; }

  /* Tables scroll instead of breaking the layout */
  .stChatMessage table {
    display: block; overflow-x: auto; max-width: 100%;
    border-collapse: collapse; margin: .7rem 0; font-size: .89rem;
  }
  .stChatMessage th {
    text-align: left; font-weight: 620; font-size: .78rem;
    text-transform: uppercase; letter-spacing: .04em; opacity: .7;
    border-bottom: 1.5px solid var(--hairline); padding: .5rem .7rem;
  }
  .stChatMessage td { padding: .5rem .7rem; border-bottom: 1px solid var(--hairline); }

  .stChatMessage blockquote {
    border-left: 3px solid var(--accent); margin: .7rem 0;
    padding: .1rem 0 .1rem .85rem; opacity: .82; font-style: normal;
  }
  .stChatMessage code {
    font-size: .86em; padding: .1rem .34rem; border-radius: 4px;
    background: rgba(128,128,128,.13);
  }

  /* ---------- Provenance badges ---------- */
  .meta-row { display: flex; flex-wrap: wrap; gap: .38rem; align-items: center; margin: .7rem 0 .1rem; }
  .badge {
    display: inline-flex; align-items: center; gap: .3rem;
    font-size: .7rem; font-weight: 600; letter-spacing: .015em;
    padding: .19rem .58rem; border-radius: 999px;
    border: 1px solid var(--hairline); white-space: nowrap;
  }
  .badge-web   { background: rgba(56,132,255,.12);  border-color: rgba(56,132,255,.38); }
  .badge-local { background: rgba(35,175,110,.12);  border-color: rgba(35,175,110,.38); }
  .badge-cache { background: rgba(168,120,255,.12); border-color: rgba(168,120,255,.38); }
  .badge-kg    { background: rgba(255,160,50,.12);  border-color: rgba(255,160,50,.38); }
  .badge-muted { opacity: .66; }

  /* ---------- Source list ---------- */
  .src-item { font-size: .83rem; padding: .26rem 0; display: flex; gap: .5rem; align-items: baseline; }
  .src-num {
    flex: 0 0 1.35rem; font-size: .7rem; font-weight: 600;
    opacity: .45; font-variant-numeric: tabular-nums;
  }
  .src-item a { text-decoration: none; }
  .src-item a:hover { text-decoration: underline; }
  .src-domain { font-weight: 600; }
  .src-path { opacity: .5; }

  /* ---------- Chrome ---------- */
  [data-testid="stSidebar"] { border-right: 1px solid var(--hairline); }
  [data-testid="stSidebar"] h3 {
    font-size: .74rem !important; text-transform: uppercase;
    letter-spacing: .07em; opacity: .55; font-weight: 650;
    margin-bottom: .5rem !important;
  }
  [data-testid="stMetricValue"] { font-size: 1.28rem; }
  .stChatInput textarea { font-size: .95rem; }
  footer, #MainMenu, [data-testid="stDecoration"] { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

ROUTE_STYLE = {
    "web":             ("badge-web",   "🌐", "Live web"),
    "local":           ("badge-local", "📚", "Knowledge base"),
    "cache":           ("badge-cache", "⚡", "Cached"),
    "knowledge-graph": ("badge-kg",    "🕸", "Knowledge graph"),
    "curated":         ("badge-kg",    "✓",  "Verified answer"),
    "general":         ("badge-muted", "💡", "General knowledge"),
    "snippet":         ("badge-web",   "⚡", "Search snippet"),
    "site":            ("badge-web",   "🔗", "Site read"),
}

# Which engine found the sources. Shown because the provider can change
# between two otherwise identical questions — Google's free tier stops at 100
# queries a day and the pipeline falls back to DuckDuckGo silently.
SEARCH_PROVIDER_STYLE = {
    "google": ("🔎", "Google"),
    "duckduckgo": ("🦆", "DuckDuckGo"),
}

INTENT_ICON = {
    "attribute_lookup": "🎯", "fact_lookup": "🎯", "definition": "📖",
    "comparison": "⚖️", "recommendation": "🏆", "news_query": "📰",
    "how_to": "🛠", "open_question": "💬",
}

EXAMPLES = [
    ("🎯", "Who is the CEO of Vitalis Health?"),
    ("⚖️", "Compare vitamin D2 and vitamin D3"),
    ("🏆", "Protein-rich foods to gain muscle"),
    ("📰", "Top gaining Indian stocks today"),
]


def pretty_url(url: str) -> str:
    try:
        p = urlparse(url)
        domain = p.netloc.replace("www.", "")
        path = (p.path or "").rstrip("/")
        if len(path) > 46:
            path = path[:43] + "..."
        return f'<span class="src-domain">{domain}</span><span class="src-path">{path}</span>'
    except Exception:
        return url


def render_meta(stats: dict) -> None:
    """Provenance badges + collapsible source list for one answer."""
    if not stats:
        return
    cls, icon, label = ROUTE_STYLE.get(stats.get("route"), ("badge-muted", "•", "—"))
    chips = [f'<span class="badge {cls}">{icon} {label}</span>']

    intent = stats.get("intent")
    if intent:
        chips.append(
            f'<span class="badge badge-muted">{INTENT_ICON.get(intent, "💬")} '
            f'{intent.replace("_", " ")}</span>'
        )
    # Which search engine actually answered. With a fallback in play, two
    # identical-looking answers can come from different engines, and without
    # this "why did this answer change?" has no visible explanation.
    provider = stats.get("search_provider")
    if provider:
        icon, label = SEARCH_PROVIDER_STYLE.get(
            provider, ("🔎", provider.replace("_", " ")))
        chips.append(f'<span class="badge badge-muted">{icon} {label}</span>')

    if stats.get("pages_read"):
        n = stats["pages_read"]
        chips.append(f'<span class="badge badge-muted">📄 {n} source{"s" if n != 1 else ""}</span>')
    if stats.get("elapsed"):
        chips.append(f'<span class="badge badge-muted">⏱ {stats["elapsed"]:.1f}s</span>')

    # How much of what was written could be found in the retrieved sources.
    g = stats.get("grounding")
    if g is not None:
        cls = "badge-local" if g >= 0.75 else ("badge-kg" if g >= 0.5 else "badge-web")
        chips.append(f'<span class="badge {cls}">🔍 {g:.0%} grounded</span>')

    st.markdown(f'<div class="meta-row">{"".join(chips)}</div>', unsafe_allow_html=True)

    unverified = stats.get("unverified") or []
    if unverified:
        with st.expander(f"⚠  Not found in sources ({len(unverified)})", expanded=False):
            st.caption("These specifics were written by the model but do not appear in "
                       "the retrieved pages. They may still be correct — check them "
                       "before relying on them.")
            st.markdown(" · ".join(f"`{u}`" for u in unverified))

    sources = stats.get("sources") or []
    if sources:
        with st.expander(f"📄  Sources ({len(sources)})", expanded=False):
            for i, src in enumerate(sources, 1):
                st.markdown(
                    f'<div class="src-item"><span class="src-num">{i:02d}</span>'
                    f'<a href="{src}" target="_blank">{pretty_url(src)}</a></div>',
                    unsafe_allow_html=True,
                )


def render_feedback(idx: int, query: str, answer: str, stats: dict) -> None:
    """
    Approve / reject controls.

    Approving promotes the answer into the vector store as a verified Q&A pair,
    so an equivalent question later is answered from it directly. Rejecting logs
    the question as a knowledge gap to index.
    """
    import feedback as fb

    state_key = f"fb_{idx}"
    given = st.session_state.get(state_key)

    if given == "up":
        st.caption("✓ Saved as a verified answer — reused for similar questions.")
        return
    if given == "down":
        st.caption("✓ Logged as a knowledge gap.")
        return

    c1, c2, _ = st.columns([1, 1, 8])
    if c1.button("👍", key=f"up_{idx}", help="Correct — save and reuse this answer"):
        fb.record_feedback(query, answer, "up", stats=stats)
        if fb.promote_answer(query, answer, stats.get("sources")):
            st.session_state[state_key] = "up"
            st.rerun()
        else:
            st.warning("Could not save to the knowledge base — see the server log.")
    if c2.button("👎", key=f"down_{idx}", help="Wrong or unhelpful — log as a gap"):
        fb.record_feedback(query, answer, "down", stats=stats)
        st.session_state[state_key] = "down"
        st.rerun()


# ---------------------------------------------------------------
# Session state
# ---------------------------------------------------------------
for key, default in (("messages", []), ("convo_history", []), ("pending", None)):
    if key not in st.session_state:
        st.session_state[key] = default

# --- Persistent history --------------------------------------------------
# `st.session_state` is browser memory: a refresh emptied it. The answers this
# product works hardest to get right — sourced, grounded, with provenance —
# are exactly the ones a user wants to return to, and one that cannot be found
# again might as well not have been given.
#
# The session id lives in the URL, so a refresh keeps it and a new tab starts
# clean. It separates sessions on a shared instance; it is NOT authentication
# and does not pretend to be.
import conversations as conv

if "session_id" not in st.session_state:
    sid = st.query_params.get("s")
    st.session_state.session_id = sid or conv.new_session_id()
    st.query_params["s"] = st.session_state.session_id

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = conv.create(st.session_state.session_id)
    # Reopening the app resumes the most recent conversation rather than
    # presenting an empty window beside a sidebar full of past ones.
    previous = conv.recent(st.session_state.session_id, limit=1)
    if previous and not st.session_state.messages:
        st.session_state.conversation_id = previous[0]["id"]
        for m in conv.messages(previous[0]["id"]):
            st.session_state.messages.append(
                {"role": m["role"], "content": m["content"], "stats": m["stats"]})
        st.session_state.convo_history = conv.convo_history(previous[0]["id"])

# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📚 Knowledge base")
    try:
        import factory, config
        count = factory.chroma._collection.count()
        st.metric("Indexed chunks", f"{count:,}")
        if count == 0:
            st.warning(
                "Empty — every question will use the slower live-web path.\n\n"
                "Populate it with:\n\n`python indexer.py --query \"your topic\"`"
            )
        st.caption(f"Embedding · {config.EMBEDDING_CONFIG['model_name'].split('/')[-1]}")
        st.caption(f"Model · {config.LLM_CONFIG['model_name']}")
        st.caption(f"Reranker · {'on' if factory.USE_CROSS_ENCODER else 'off'}")
    except Exception as e:
        st.error(f"Backend unavailable: {e}")

    st.divider()
    st.markdown("### 🧠 Model pool")
    try:
        import llm as _llm
        rows = _llm.pool_status()
        ready = [r for r in rows if r[2] == 0]
        st.caption(f"{len(ready)} of {len(rows)} models available")
        for model, provider, wait, toks in rows:
            short = model.split("/")[-1]
            if wait == 0:
                st.markdown(f"- ✅ `{short}` — {toks:,} tok today")
            else:
                mins = wait / 60
                when = f"{mins:.0f}m" if mins >= 1 else f"{wait:.0f}s"
                st.markdown(f"- ⏳ `{short}` — resets in {when}")
        if not ready:
            st.error("Every model is rate-limited. Cached answers still work.")
        import config as _cfg
        if not _cfg.OPENROUTER_API_KEY:
            st.caption("Set OPENROUTER_API_KEY to add more models (separate quota).")
    except Exception as e:
        st.caption(f"Pool unavailable: {e}")

    st.divider()
    st.markdown("### 🔋 Daily budget")
    try:
        import cache as _cm
        b = _cm.token_budget_status()
        st.progress(b["fraction"], text=f"{b['used']:,} / {b['limit']:,} tokens")
        if b["fraction"] >= 0.9:
            st.error("Almost out of today's allowance. Further questions will fail "
                     "until it resets. Cached answers still work.")
        elif b["fraction"] >= 0.7:
            st.warning("Over 70% of today's token allowance used.")
        st.caption("Estimated, not the provider's own count. Groq free tier: "
                   "200,000 tokens/day.")
    except Exception as e:
        st.caption(f"Budget unavailable: {e}")

    st.divider()
    st.markdown("### ⚡ Cache")
    try:
        import cache as cache_mod
        cs = cache_mod.stats()
        tiers = ["memory"]
        if cs.get("sqlite"):
            tiers.append("disk")
        if cs.get("redis"):
            tiers.append("redis")
        st.caption(f"Tiers · {' → '.join(tiers)}")
        if cs.get("sqlite_entries") is not None:
            st.caption(f"Cached entries · {cs['sqlite_entries']:,}")
        # Answers are cached for 24h. After a change to prompts, routing or
        # retrieval, entries produced by the OLD pipeline are still served —
        # which looks exactly like "the fix did not work".
        if st.button("🗑  Clear cached answers", use_container_width=True,
                     help="Do this after any change to prompts, routing or retrieval, "
                          "otherwise answers from the previous version keep being served."):
            cache_mod.clear()
            st.success("Answer cache cleared. Ask again for a fresh answer.")
    except Exception as e:
        st.caption(f"Cache stats unavailable: {e}")

    st.divider()
    st.markdown("### 🌐 Sources")
    try:
        import cache as _c
        rows = _c.domain_stats_summary(limit=40)
        if not rows:
            st.caption("No fetch history yet.")
        else:
            good = [r for r in rows if r[3] >= 0.5]
            bad = [r for r in rows if r[3] < 0.5]
            c1, c2 = st.columns(2)
            c1.metric("Reachable", len(good))
            c2.metric("Blocking", len(bad))
            if bad:
                with st.expander(f"Sites we could not read ({len(bad)})"):
                    st.caption(
                        "No content was extracted on the attempts made. That can mean the "
                        "site blocks automated access, that it renders entirely in the "
                        "browser, or simply that the page was empty. These are "
                        "deprioritised in ranking; their search snippet is still used."
                    )
                    for dom, ok, fail, rate in bad:
                        st.markdown(f"- `{dom}` — read {ok} of {ok + fail} attempts")
            if st.button("Reset source stats", use_container_width=True,
                         help="Clears learned fetch history. Do this after changing "
                              "fetching behaviour, so old results stop influencing ranking."):
                removed = _c.clear_domain_stats()
                st.success(f"Cleared {removed} domain record(s).")
                st.rerun()
    except Exception as e:
        st.caption(f"Source stats unavailable: {e}")

    st.divider()
    st.markdown("### 🎓 Learning")
    try:
        import feedback as fb
        summary = fb.usage_summary()
        c1, c2 = st.columns(2)
        c1.metric("Verified answers", fb.curated_count())
        c2.metric("Questions asked", summary.get("total", 0))
        if summary.get("median_latency"):
            st.caption(f"Median response · {summary['median_latency']:.1f}s")
        if summary.get("routes"):
            mix = " · ".join(f"{k} {v}" for k, v in sorted(
                summary["routes"].items(), key=lambda x: -x[1]))
            st.caption(f"Routes · {mix}")

        gaps = fb.failing_topics(limit=10)
        if gaps:
            with st.expander(f"Knowledge gaps ({len(gaps)})"):
                st.caption("Questions rated unhelpful. Index these to close them:")
                for g in gaps:
                    st.markdown(f"- {g}")
                st.code("python indexer.py --file gaps.txt", language="bash")
                st.download_button("Download as gaps.txt", "\n".join(gaps),
                                   file_name="gaps.txt", mime="text/plain",
                                   use_container_width=True)
    except Exception as e:
        st.caption(f"Learning stats unavailable: {e}")

    st.divider()
    st.markdown("### 💬 Conversations")
    if st.button("✚  New conversation", use_container_width=True):
        st.session_state.conversation_id = conv.create(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.convo_history = []
        st.rerun()

    # Past conversations survive a refresh; the current one is marked.
    try:
        for row in conv.recent(st.session_state.session_id, limit=12):
            current = row["id"] == st.session_state.conversation_id
            label = f"{'▸ ' if current else ''}{row['title']}"
            if st.button(label, key=f"conv-{row['id']}", use_container_width=True,
                         disabled=current):
                st.session_state.conversation_id = row["id"]
                st.session_state.messages = [
                    {"role": m["role"], "content": m["content"], "stats": m["stats"]}
                    for m in conv.messages(row["id"])]
                st.session_state.convo_history = conv.convo_history(row["id"])
                st.rerun()
    except Exception as e:
        st.caption(f"History unavailable: {e}")

    st.caption(f"{len(st.session_state.messages)} messages in this conversation")
    if st.session_state.messages and st.button("🗑  Delete this conversation",
                                               use_container_width=True):
        conv.delete(st.session_state.conversation_id)
        st.session_state.conversation_id = conv.create(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.convo_history = []
        st.rerun()

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"## {m['role'].title()}\n\n{m['content']}" for m in st.session_state.messages
        )
        st.download_button("⬇  Export transcript", transcript,
                           file_name=f"transcript-{time.strftime('%Y%m%d-%H%M')}.md",
                           mime="text/markdown", use_container_width=True)

    st.divider()
    st.caption(
        "Answers are grounded in retrieved sources. Citations that do not match "
        "a retrieved page are removed automatically."
    )

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.markdown(
    '<div class="app-header">'
    '<div class="app-mark">◆</div>'
    '<div>'
    '<p class="app-title">Research Assistant</p>'
    '<p class="app-sub">Grounded answers from your knowledge base, with live web fallback. '
    'Every claim is traceable to a source.</p>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------
# History
# ---------------------------------------------------------------
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_meta(msg.get("stats") or {})
            if msg.get("question"):
                render_feedback(i, msg["question"], msg["content"], msg.get("stats") or {})

# Example prompts, shown only on an empty conversation
if not st.session_state.messages:
    st.caption("Try one of these")
    cols = st.columns(len(EXAMPLES))
    for col, (icon, example) in zip(cols, EXAMPLES):
        if col.button(f"{icon}  {example}", use_container_width=True,
                      key=f"ex_{example[:24]}"):
            st.session_state.pending = example
            st.rerun()

# ---------------------------------------------------------------
# Input + answer
# ---------------------------------------------------------------
prompt = st.chat_input("Ask anything — I will cite my sources") or st.session_state.pending
st.session_state.pending = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.convo_history.append(f"User: {prompt}")
    conv.add_message(st.session_state.conversation_id, "user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        stats: dict = {}
        try:
            from rag_core import answer_question_dynamic

            with st.spinner("Searching and reading sources..."):
                stream = (str(c) for c in answer_question_dynamic(
                    prompt,
                    convo_history=st.session_state.convo_history,
                    stats=stats,
                ))
                answer = st.write_stream(stream)

            render_meta(stats)

            import feedback as fb
            fb.log_interaction(prompt, answer, stats)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "stats": stats,
                 "question": prompt}
            )
            st.session_state.convo_history.append(f"Assistant: {answer}")
            # Provenance is stored with the text, so a reopened conversation
            # keeps its badges — an answer replayed without its sources is an
            # unattributed claim.
            conv.add_message(st.session_state.conversation_id, "assistant",
                             answer, stats=stats)
            # Re-run so the feedback controls render against a stored message.
            st.rerun()
            # Keep the history window small; it is only used for pronoun resolution.
            if len(st.session_state.convo_history) > 10:
                st.session_state.convo_history = st.session_state.convo_history[-10:]

        except Exception as e:
            # Log the detail, show the user something actionable.
            import logging
            logging.exception("Query failed")
            msg = ("Something went wrong while answering. The details are in the server "
                   f"log.\n\n`{type(e).__name__}`")
            st.error(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg, "stats": {}})
