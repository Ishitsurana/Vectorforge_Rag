import requests
import streamlit as st
import streamlit_shadcn_ui as ui

BACKEND_URL = "http://localhost:8000/ask"

MODE_LABELS = {
    "Hybrid Search": "hybrid",
    "Semantic Search": "semantic",
    "Keyword Search": "keyword",
    "No RAG (Vanilla LLM)": "none",
}

SAMPLE_QUESTIONS = [
    "What is the hostel curfew time?",
    "What is Form F1.3 used for?",
    "What happens if I miss my final exam because I am sick?",
    "Who won the 2020 world cup?",
]

st.set_page_config(page_title="CampusHelp AI", page_icon="🎓", layout="centered")

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 5rem; max-width: 820px; }
    .source-box {
        background: #18181b;
        border: 1px solid #27272a;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #d4d4d8;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_query" not in st.session_state:
    st.session_state.pending_query = None

with st.sidebar:
    st.markdown("### Sample Questions")
    for idx, q in enumerate(SAMPLE_QUESTIONS):
        if st.button(q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_query = q

    st.divider()
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.title("CampusHelp AI")
st.caption("NITK Surathkal Academic & Hostel Rulebook Assistant — Compare No RAG, Keyword, Semantic, and Hybrid Search live.")

selected_label = ui.tabs(
    options=list(MODE_LABELS.keys()),
    default_value="Hybrid Search",
    key="search_mode_tabs",
)
search_mode = MODE_LABELS[selected_label]


def render_sources(sources: list[dict], key_prefix: str):
    with st.expander("View Retrieved Sources"):
        if not sources:
            st.info("No sources retrieved (No RAG mode).")
            return
        for src_idx, src in enumerate(sources):
            ui.badges(badge_list=[(src["id"], "secondary")], key=f"{key_prefix}_{src_idx}")
            st.markdown(f"<div class='source-box'>{src['text']}</div>", unsafe_allow_html=True)


for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            badge_variant = "destructive" if msg["mode_label"].startswith("No RAG") else "default"
            ui.badges(
                badge_list=[(msg["mode_label"], badge_variant)],
                key=f"mode_badge_{msg_idx}",
            )
        st.write(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []), f"hist_{msg_idx}")


user_query = st.chat_input("Ask a question about the NITK rulebook...")
if st.session_state.pending_query:
    user_query = st.session_state.pending_query
    st.session_state.pending_query = None

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        badge_variant = "destructive" if selected_label.startswith("No RAG") else "default"
        ui.badges(badge_list=[(selected_label, badge_variant)], key=f"live_mode_{len(st.session_state.messages)}")
        with st.spinner("Searching & generating..."):
            try:
                resp = requests.post(
                    BACKEND_URL,
                    json={"query": user_query, "search_mode": search_mode},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.RequestException as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                err_msg = f"Backend error: {exc}\n\n{detail}"
                st.error(err_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": err_msg,
                        "mode_label": selected_label,
                        "sources": [],
                    }
                )
            else:
                answer = data.get("answer", "")
                sources = data.get("sources", [])
                st.write(answer)
                render_sources(sources, f"live_{len(st.session_state.messages)}")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "mode_label": selected_label,
                        "sources": sources,
                    }
                )
