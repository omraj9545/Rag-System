import html
import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

STARTER_PROMPTS = [
    "Summarize the main points of my documents.",
    "List key skills, methods, or findings.",
    "What gaps or limitations are mentioned?",
]

st.set_page_config(
    page_title="RAG AI Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --bg-canvas: #12161C;
    --bg-sidebar: #161C24;
    --bg-surface: #1B222C;
    --bg-surface-hover: #212A36;
    --border-subtle: #26303E;
    --border-strong: #344154;
    --text-primary: #EAE6DF;
    --text-secondary: #9AA3B2;
    --accent: #D4A359;
    --accent-hover: #E2B874;
    --accent-soft: rgba(212, 163, 89, 0.14);
    --accent-border: rgba(212, 163, 89, 0.38);
    --success: #4ADE80;
    --success-soft: rgba(74, 222, 128, 0.12);
    --success-border: rgba(74, 222, 128, 0.32);
    --warn: #F0B45A;
    --warn-soft: rgba(240, 180, 90, 0.12);
    --warn-border: rgba(240, 180, 90, 0.34);
    --danger: #F27474;
    --danger-soft: rgba(242, 116, 116, 0.12);
    --danger-border: rgba(242, 116, 116, 0.38);
    --font-ui: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    --font-mono: ui-monospace, "Cascadia Code", "SFMono-Regular", Consolas, monospace;
}

/* Global typography & browser surfaces (keeps Streamlit icon ligatures intact) */
.stApp {
    background-color: var(--bg-canvas);
    color: var(--text-primary);
    font-family: var(--font-ui);
    caret-color: var(--accent);
}
.stApp ::selection {
    background: var(--accent-soft);
    color: var(--text-primary);
}
.stApp header[data-testid="stHeader"] {
    background: var(--bg-canvas);
    border-bottom: 1px solid var(--border-subtle);
}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {
    font-family: var(--font-ui);
}

/* Remove Streamlit default heading padding inside custom HTML headings */
.stApp h1.app-title,
.stApp h2.empty-title,
.stApp h3.sidebar-section-title {
    font-family: var(--font-ui) !important;
    padding: 0 !important;
}

/* Subtle custom scrollbars */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
::-webkit-scrollbar-track {
    background: transparent;
}
::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #46556C;
}

/* Centered reading column inside main pane */
[data-testid="stMainBlockContainer"] {
    max-width: 820px;
    padding-top: 3.75rem;
    padding-bottom: 3rem;
}

/* Sidebar shell (comfortable fixed width when expanded) */
[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar);
    border-right: 1px solid var(--border-subtle);
}
[data-testid="stSidebar"][aria-expanded="true"] {
    min-width: 288px !important;
    width: 304px !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 1.5rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

/* App header */
.app-header {
    padding-bottom: 1rem;
    margin-bottom: 1.35rem;
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 0.9rem;
    flex-wrap: wrap;
}
.app-title {
    margin: 0 !important;
    font-size: 1.85rem !important;
    font-weight: 650 !important;
    letter-spacing: -0.025em !important;
    color: var(--text-primary) !important;
    line-height: 1.18 !important;
}
.app-subtitle {
    margin: 0.32rem 0 0 0;
    font-size: 0.93rem;
    color: var(--text-secondary);
    line-height: 1.45;
}
.scope-pill {
    display: inline-flex;
    align-items: center;
    padding: 4px 11px;
    border-radius: 999px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
    font-size: 0.76rem;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* Sidebar section titles & stats */
.sidebar-section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: nowrap;
    margin: 0.15rem 0 0.7rem 0;
}
.sidebar-section-title {
    margin: 0 !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    letter-spacing: 0.005em !important;
    white-space: nowrap;
}
.count-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent);
    font-size: 0.72rem;
    font-weight: 600;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    flex-shrink: 0;
}
.sidebar-divider {
    border: 0;
    border-top: 1px solid var(--border-subtle);
    margin: 1.15rem 0;
}

/* Document rows in sidebar */
.doc-item {
    padding: 10px 12px;
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    background: var(--bg-surface);
    margin-bottom: 4px;
    transition: border-color 160ms cubic-bezier(0.22, 1, 0.36, 1),
                background-color 160ms cubic-bezier(0.22, 1, 0.36, 1);
}
.doc-item:hover {
    border-color: var(--border-strong);
    background: var(--bg-surface-hover);
}
.doc-title {
    font-size: 0.87rem;
    font-weight: 600;
    color: var(--text-primary);
    line-height: 1.35;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.doc-meta {
    margin-top: 3px;
    font-size: 0.74rem;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* Empty states */
.empty-state {
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    background: var(--bg-surface);
    padding: 1.45rem 1.5rem;
    text-align: left;
    margin-top: 0.25rem;
}
.empty-title {
    margin: 0 0 0.4rem 0 !important;
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    line-height: 1.35 !important;
}
.empty-body {
    margin: 0;
    font-size: 0.92rem;
    color: var(--text-secondary);
    line-height: 1.55;
    max-width: 62ch;
}
.starter-label {
    margin: 1.2rem 0 0.55rem 0;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--text-secondary);
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: transparent;
    padding: 0.9rem 0;
    border-bottom: 1px solid rgba(38, 48, 62, 0.55);
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    font-size: 0.96rem;
    line-height: 1.62;
    color: var(--text-primary);
    max-width: 72ch;
}
[data-testid="stChatInput"] textarea {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    transition: border-color 160ms ease, box-shadow 160ms ease;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px var(--accent-soft) !important;
}

/* Status pills */
.status-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 0.45rem 0 0.6rem 0;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    font-variant-numeric: tabular-nums;
}
.status-grounded {
    background: var(--success-soft);
    border: 1px solid var(--success-border);
    color: var(--success);
}
.status-ungrounded {
    background: var(--warn-soft);
    border: 1px solid var(--warn-border);
    color: var(--warn);
}

/* Retrieved source cards (full hairline border + similarity meter) */
.source-card {
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    background: var(--bg-surface);
    padding: 12px 14px;
    margin-bottom: 10px;
}
.source-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 8px;
}
.source-id-group {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
}
.cite-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 24px;
    height: 22px;
    padding: 0 6px;
    border-radius: 5px;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--accent);
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}
.source-doc-name {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-primary);
}
.source-meta {
    font-size: 0.74rem;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
}
.score-meter {
    display: inline-flex;
    align-items: center;
    gap: 7px;
}
.score-track {
    width: 64px;
    height: 5px;
    border-radius: 999px;
    background: var(--border-subtle);
    overflow: hidden;
}
.score-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
}
.score-value {
    font-size: 0.74rem;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
}
.source-excerpt {
    font-size: 0.88rem;
    line-height: 1.55;
    color: #D6D2CA;
    white-space: pre-wrap;
    margin: 0;
}
.source-context {
    font-size: 0.78rem;
    line-height: 1.45;
    color: var(--text-secondary);
    background: rgba(212, 163, 89, 0.07);
    border: 1px solid rgba(212, 163, 89, 0.22);
    border-radius: 6px;
    padding: 6px 9px;
    margin-bottom: 8px;
}
.doc-badge {
    display: inline-block;
    margin-top: 5px;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-family: var(--font-mono);
    letter-spacing: 0.01em;
}
.doc-badge-ctx {
    background: var(--success-soft);
    border: 1px solid var(--success-border);
    color: var(--success);
}
.doc-badge-basic {
    background: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    color: var(--text-secondary);
}
.expanded-list {
    margin: 6px 0 0 0;
    padding-left: 1.1rem;
    color: var(--text-secondary);
    font-size: 0.76rem;
    line-height: 1.45;
}

/* Trace summary strip */
.trace-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin-bottom: 10px;
}
.trace-cell {
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    background: var(--bg-surface);
    padding: 8px 10px;
}
.trace-label {
    font-size: 0.71rem;
    color: var(--text-secondary);
    margin-bottom: 2px;
}
.trace-val {
    font-size: 0.96rem;
    font-weight: 600;
    color: var(--text-primary);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
}
.trace-foot {
    font-size: 0.75rem;
    color: var(--text-secondary);
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    line-height: 1.5;
}

/* Buttons, expanders, file uploader polish */
div.stButton > button {
    border-radius: 7px;
    border: 1px solid var(--border-strong);
    background: var(--bg-surface);
    color: var(--text-primary);
    font-size: 0.84rem;
    font-weight: 500;
    transition: border-color 160ms cubic-bezier(0.22, 1, 0.36, 1),
                background-color 160ms cubic-bezier(0.22, 1, 0.36, 1),
                color 160ms cubic-bezier(0.22, 1, 0.36, 1);
}
div.stButton > button:hover {
    border-color: var(--accent-border);
    background: var(--bg-surface-hover);
    color: var(--text-primary);
}
div.stButton > button:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
}
div.stButton > button[kind="primary"] {
    background: var(--accent);
    border-color: var(--accent);
    color: #12161C;
    font-weight: 600;
}
div.stButton > button[kind="primary"]:hover {
    background: var(--accent-hover);
    border-color: var(--accent-hover);
    color: #12161C;
}

[data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
    min-height: 30px;
    padding: 3px 10px;
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-bottom: 10px;
}
[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
    border-color: var(--danger-border);
    background: var(--danger-soft);
    color: var(--danger);
}
[data-testid="stMain"] [data-testid="stHorizontalBlock"] div.stButton > button {
    min-height: 70px;
    padding: 12px 14px;
    justify-content: flex-start;
    text-align: left;
    line-height: 1.4;
    white-space: normal;
}

[data-testid="stExpander"] {
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    background: rgba(27, 34, 44, 0.45);
    margin-top: 6px;
}
[data-testid="stExpander"] summary {
    font-size: 0.84rem;
    color: var(--text-secondary);
}
[data-testid="stExpander"] summary:hover {
    color: var(--text-primary);
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-surface);
    border: 1px dashed var(--border-strong);
    border-radius: 8px;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--accent-border);
}

/* Responsive trace grid */
@media (max-width: 640px) {
    .trace-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
""",
    unsafe_allow_html=True,
)


def check_backend() -> bool:
    try:
        response = requests.get(f"{API_URL}/", timeout=2)
        return response.ok
    except Exception:
        return False


def format_pages(page_start: int, page_end: int) -> str:
    return f"p. {page_start}" if page_start == page_end else f"pp. {page_start}-{page_end}"


def extract_error_detail(response: requests.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and data.get("detail"):
            return str(data["detail"])
    except Exception:
        pass
    return f"HTTP {response.status_code}: {response.text[:300]}"


def get_documents():
    try:
        res = requests.get(f"{API_URL}/documents/", timeout=10)
        if res.ok:
            return res.json()
    except Exception as exc:
        st.sidebar.error(f"Could not load documents: {exc}")
    return []


def render_status_pill(grounded: bool, source_count: int):
    if grounded:
        noun = "source" if source_count == 1 else "sources"
        st.markdown(
            f"<div class='status-row'><span class='status-pill status-grounded'>"
            f"Grounded &middot; {source_count} {noun}</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div class='status-row'><span class='status-pill status-ungrounded'>"
            "Insufficient context &middot; generation skipped</span></div>",
            unsafe_allow_html=True,
        )


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        cards_html = []
        for src in sources:
            pages = format_pages(src["page_start"], src["page_end"])
            title = html.escape(str(src["document_title"]))
            filename = html.escape(str(src["filename"]))
            excerpt = html.escape(str(src["text"]))
            score = max(0.0, min(1.0, float(src["score"])))
            pct = int(round(score * 100))
            meta_line = f"{filename} &middot; {pages} &middot; Chunk {src['chunk_index']}"
            if src.get("vector_score") is not None:
                meta_line += f" &middot; vec {float(src['vector_score']):.3f}"
            if src.get("bm25_score") is not None:
                meta_line += f" &middot; bm25 {float(src['bm25_score']):.2f}"
            if src.get("rrf_score") is not None:
                meta_line += f" &middot; rrf {float(src['rrf_score']):.4f}"
            ctx_prefix = src.get("context_prefix")
            ctx_html = (
                f"<div class='source-context'><strong>Context:</strong> {html.escape(str(ctx_prefix))}</div>"
                if ctx_prefix
                else ""
            )
            cards_html.append(
                f"<div class='source-card'>"
                f"<div class='source-head'>"
                f"<div class='source-id-group'>"
                f"<span class='cite-badge'>{src['citation_id']}</span>"
                f"<div>"
                f"<div class='source-doc-name'>{title}</div>"
                f"<div class='source-meta'>{meta_line}</div>"
                f"</div>"
                f"</div>"
                f"<div class='score-meter'>"
                f"<div class='score-track'><div class='score-fill' style='width:{pct}%'></div></div>"
                f"<span class='score-value'>{score:.3f}</span>"
                f"</div>"
                f"</div>"
                f"{ctx_html}"
                f"<p class='source-excerpt'>{excerpt}</p>"
                f"</div>"
            )
        st.markdown("".join(cards_html), unsafe_allow_html=True)


def render_trace(trace):
    if not trace:
        return
    with st.expander("Query details", expanded=False):
        provider = trace.get("provider")
        model = trace.get("model")
        model_label = (
            html.escape(f"{provider} / {model}")
            if provider and model
            else "Skipped (no chunks above threshold)"
        )
        if trace.get("reranked") and trace.get("rerank_model"):
            rerank_label = html.escape(f"{trace['rerank_model']} ({trace.get('rerank_candidates', 0)} candidates)")
        elif trace.get("rerank_fallback"):
            rerank_label = html.escape(f"{trace.get('rerank_model') or 'reranker'} (fallback to vector order)")
        else:
            rerank_label = "Off / skipped"
        hybrid_label = "BM25 + Vector (RRF)" if trace.get("hybrid_used") else "Vector only"
        expanded_queries = trace.get("expanded_queries") or []
        exp_items_html = ""
        if len(expanded_queries) > 1:
            items = "".join(f"<li>{html.escape(str(q))}</li>" for q in expanded_queries)
            exp_items_html = f"<ul class='expanded-list'>{items}</ul>"
        elif trace.get("expansion_fallback"):
            exp_items_html = "<div class='trace-foot'>Query expansion fell back to original question.</div>"
        st.markdown(
            f"<div class='trace-grid'>"
            f"<div class='trace-cell'><div class='trace-label'>Retrieved</div><div class='trace-val'>{trace['retrieved_count']}</div></div>"
            f"<div class='trace-cell'><div class='trace-label'>Kept</div><div class='trace-val'>{trace['kept_count']}</div></div>"
            f"<div class='trace-cell'><div class='trace-label'>Context chars</div><div class='trace-val'>{trace['context_chars']}</div></div>"
            f"<div class='trace-cell'><div class='trace-label'>Total latency</div><div class='trace-val'>{trace['total_ms']:.0f} ms</div></div>"
            f"</div>"
            f"<div class='trace-foot'>"
            f"Expand {trace.get('expansion_ms', 0.0):.0f} ms &middot; "
            f"Embed {trace['embed_ms']:.0f} ms &middot; "
            f"Retrieve {trace['retrieve_ms']:.0f} ms &middot; "
            f"Rerank {trace.get('rerank_ms', 0.0):.0f} ms &middot; "
            f"Generate {trace['generate_ms']:.0f} ms<br>"
            f"Search: {hybrid_label} (dense {trace.get('dense_hits', 0)}, bm25 {trace.get('bm25_hits', 0)}) &middot; "
            f"Top-K {trace['top_k']} &middot; Min score {trace['min_score']:.2f}<br>"
            f"Reranker: {rerank_label}<br>"
            f"Model: {model_label}"
            f"</div>"
            f"{exp_items_html}",
            unsafe_allow_html=True,
        )


def run_rag_query(
    question: str,
    selected_doc_ids,
    top_k: int,
    min_score: float,
    use_hybrid: bool,
    use_query_expansion: bool,
    use_rerank: bool,
    candidate_k: int,
    show_trace: bool,
):
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["messages"][-6:]
    ]
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and drafting answer..."):
            payload = {
                "question": question,
                "document_ids": selected_doc_ids or None,
                "top_k": top_k,
                "min_score": min_score,
                "use_hybrid": use_hybrid,
                "use_query_expansion": use_query_expansion,
                "use_rerank": use_rerank,
                "candidate_k": candidate_k if (use_rerank or use_hybrid or use_query_expansion) else None,
                "history": history_payload,
            }
            try:
                res = requests.post(f"{API_URL}/rag/query", json=payload, timeout=60)
                if res.ok:
                    data = res.json()
                    answer = data["answer"]
                    grounded = data["grounded"]
                    sources = data.get("sources", [])
                    trace = data.get("trace")

                    st.markdown(answer)
                    render_status_pill(grounded, len(sources))
                    render_sources(sources)
                    if show_trace:
                        render_trace(trace)

                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "grounded": grounded,
                            "sources": sources,
                            "trace": trace,
                        }
                    )
                else:
                    err = extract_error_detail(res)
                    st.error(err)
                    st.session_state["messages"].append(
                        {
                            "role": "assistant",
                            "content": f"Error: {err}",
                            "grounded": False,
                            "sources": [],
                            "trace": None,
                        }
                    )
            except Exception as exc:
                err = f"Connection error: {exc}"
                st.error(err)
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": err,
                        "grounded": False,
                        "sources": [],
                        "trace": None,
                    }
                )


if not check_backend():
    st.error(
        f"Cannot reach the backend server at `{API_URL}`. "
        "Start the FastAPI backend and refresh this page."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "pending_question" not in st.session_state:
    st.session_state["pending_question"] = None

documents = get_documents()
doc_lookup = {d["id"]: d for d in documents}
total_chunks = sum(d.get("num_chunks", 0) for d in documents)

# ─── SIDEBAR ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div class='sidebar-section-header'>"
        "<h3 class='sidebar-section-title'>Upload PDF</h3>"
        "</div>",
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        if st.button("Index PDF", type="primary", use_container_width=True):
            with st.spinner("Indexing document..."):
                try:
                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        )
                    }
                    res = requests.post(
                        f"{API_URL}/documents/upload",
                        files=files,
                        timeout=60,
                    )
                    if res.ok:
                        info = res.json()
                        st.success(
                            f"Added {info['title']} "
                            f"({info['num_pages']}p, {info['num_chunks']} chunks)."
                        )
                        st.rerun()
                    else:
                        st.error(extract_error_detail(res))
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    st.markdown("<hr class='sidebar-divider'/>", unsafe_allow_html=True)

    pdf_label = "PDF" if len(documents) == 1 else "PDFs"
    chunk_label = "chunk" if total_chunks == 1 else "chunks"
    st.markdown(
        f"<div class='sidebar-section-header'>"
        f"<h3 class='sidebar-section-title'>Documents</h3>"
        f"<span class='count-pill'>{len(documents)} {pdf_label} &middot; {total_chunks} {chunk_label}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    selected_doc_ids = []
    if documents:
        if len(documents) > 1:
            selected_doc_ids = st.multiselect(
                "Query scope",
                options=[d["id"] for d in documents],
                format_func=lambda doc_id: doc_lookup[doc_id]["title"]
                or doc_lookup[doc_id]["filename"],
                placeholder="All documents",
                key="rag_doc_filter",
            )
        for doc in documents:
            safe_title = html.escape(str(doc["title"]))
            safe_file = html.escape(str(doc["filename"]))
            is_ctx = bool(doc.get("contextualized"))
            badge_html = (
                "<span class='doc-badge doc-badge-ctx'>Contextual</span>"
                if is_ctx
                else "<span class='doc-badge doc-badge-basic'>Not contextualized</span>"
            )
            st.markdown(
                f"<div class='doc-item'>"
                f"<div class='doc-title' title='{safe_title}'>{safe_title}</div>"
                f"<div class='doc-meta' title='{safe_file}'>{safe_file} &middot; {doc['num_pages']}p &middot; {doc['num_chunks']} ch</div>"
                f"{badge_html}"
                f"</div>",
                unsafe_allow_html=True,
            )
            if not is_ctx:
                c_re, c_rm = st.columns(2)
                if c_re.button("Re-index", key=f"reidx_{doc['id']}", use_container_width=True):
                    with st.spinner("Adding context headers..."):
                        try:
                            res = requests.post(
                                f"{API_URL}/documents/{doc['id']}/reindex",
                                timeout=120,
                            )
                            if res.ok:
                                st.rerun()
                            else:
                                st.error(extract_error_detail(res))
                        except Exception as exc:
                            st.error(f"Re-index failed: {exc}")
                if c_rm.button("Remove", key=f"del_{doc['id']}", use_container_width=True):
                    try:
                        res = requests.delete(f"{API_URL}/documents/{doc['id']}", timeout=10)
                        if res.ok:
                            st.rerun()
                        else:
                            st.error(extract_error_detail(res))
                    except Exception as exc:
                        st.error(f"Delete failed: {exc}")
            elif st.button("Remove document", key=f"del_{doc['id']}", use_container_width=True):
                try:
                    res = requests.delete(
                        f"{API_URL}/documents/{doc['id']}",
                        timeout=10,
                    )
                    if res.ok:
                        st.rerun()
                    else:
                        st.error(extract_error_detail(res))
                except Exception as exc:
                    st.error(f"Delete failed: {exc}")
    else:
        st.caption("No documents indexed yet.")

    st.markdown("<hr class='sidebar-divider'/>", unsafe_allow_html=True)

    with st.expander("Retrieval settings", expanded=False):
        top_k = st.slider("Top-K chunks", min_value=1, max_value=15, value=5)
        use_hybrid = st.toggle("Hybrid search (BM25 + vector)", value=True)
        use_query_expansion = st.toggle("Query expansion", value=True)
        use_rerank = st.toggle("Use reranker", value=True)
        candidate_k = (
            st.slider("Candidate pool", min_value=max(top_k, 10), max_value=40, value=max(top_k, 20), step=5)
            if (use_rerank or use_hybrid or use_query_expansion)
            else top_k
        )
        min_score = st.slider(
            "Min similarity score",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )
        show_trace = st.toggle("Show query details", value=True)

    if st.session_state["messages"]:
        if st.button("Clear conversation", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

# ─── MAIN WORKSPACE ───────────────────────────────────────────────────
if documents:
    scope_text = (
        f"{len(selected_doc_ids)} selected"
        if selected_doc_ids
        else f"{len(documents)} indexed"
    )
    tags = [scope_text, f"k={top_k}"]
    if use_hybrid:
        tags.append("hybrid")
    if use_query_expansion:
        tags.append("expand")
    if use_rerank:
        tags.append("rerank")
    pill_html = f"<span class='scope-pill'>{' &middot; '.join(tags)}</span>"
else:
    pill_html = ""

st.markdown(
    f"<div class='app-header'>"
    f"<div>"
    f"<h1 class='app-title'>RAG AI Assistant</h1>"
    f"<p class='app-subtitle'>Ask questions across your PDFs and inspect every cited source.</p>"
    f"</div>"
    f"{pill_html}"
    f"</div>",
    unsafe_allow_html=True,
)

if not documents:
    st.markdown(
        "<div class='empty-state'>"
        "<h2 class='empty-title'>Add a PDF to start</h2>"
        "<p class='empty-body'>"
        "Upload a document from the sidebar and select Index PDF. "
        "Every answer is drawn strictly from matching passages in your library, "
        "with page numbers and similarity scores attached."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# Render chat history or helpful starter prompts
queued_question = st.session_state["pending_question"]
if queued_question:
    st.session_state["pending_question"] = None

if not st.session_state["messages"] and not queued_question:
    st.markdown(
        "<div class='empty-state'>"
        "<h2 class='empty-title'>Ready to answer questions</h2>"
        "<p class='empty-body'>"
        "Type a question below or pick a starter prompt. Answers cite exact chunks "
        "and skip generation when nothing meets your similarity threshold."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='starter-label'>Suggested prompts</div>", unsafe_allow_html=True)
    cols = st.columns(3)
    for col, prompt in zip(cols, STARTER_PROMPTS):
        if col.button(prompt, use_container_width=True):
            st.session_state["pending_question"] = prompt
            st.rerun()
else:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_status_pill(msg.get("grounded", False), len(msg.get("sources", [])))
                render_sources(msg.get("sources", []))
                if show_trace:
                    render_trace(msg.get("trace"))

typed_question = st.chat_input("Ask a question about your documents...")
active_question = typed_question or queued_question

if active_question:
    run_rag_query(
        active_question,
        selected_doc_ids,
        top_k,
        min_score,
        use_hybrid,
        use_query_expansion,
        use_rerank,
        candidate_k,
        show_trace,
    )
