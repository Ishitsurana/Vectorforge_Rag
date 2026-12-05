import requests
import streamlit as st

BACKEND_URL = "http://localhost:8000/ask"

MODE_LABELS = {
    "No RAG (Vanilla LLM)": "none",
    "Keyword Search": "keyword",
    "Semantic Search": "semantic",
    "Hybrid Search": "hybrid",
}

st.set_page_config(page_title="CampusHelp AI", page_icon="🎓")
st.title("CampusHelp AI")
st.write("Ask questions about the NITK Surathkal Academic & Hostel Rulebook and compare search modes live.")

selected_label = st.radio("Search Mode", list(MODE_LABELS.keys()), index=3)
search_mode = MODE_LABELS[selected_label]

query = st.text_input("Your question", placeholder="e.g., What is the hostel curfew time?")

if st.button("Ask"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    BACKEND_URL,
                    json={"query": query, "search_mode": search_mode},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
            except requests.RequestException as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Backend error: {exc}\n\n{detail}")
            else:
                st.subheader("Answer")
                st.write(data.get("answer", ""))

                with st.expander("View Retrieved Sources"):
                    sources = data.get("sources", [])
                    if not sources:
                        st.info("No sources retrieved (No RAG mode).")
                    else:
                        for src in sources:
                            st.markdown(f"**{src['id']}**")
                            st.text(src["text"])
