import streamlit as st
from dotenv import load_dotenv
from src.rag_pipeline import build_rag_chain, load_vectorstore

load_dotenv()
st.set_page_config(page_title="Invest Telangana Summit RAG", page_icon="📊", layout="wide")
st.title("Invest Telangana Global Summit 2026")
st.caption("Ask questions grounded in the supplied three-page executive report.")

@st.cache_resource(show_spinner="Loading the local index and Gemini model...")
def get_chain():
    return build_rag_chain(load_vectorstore())

try:
    rag = get_chain()
except Exception as exc:
    st.error(f"Could not initialize the RAG application: {exc}")
    st.info("Check your .env file and run `python -m src.ingest` before starting Streamlit.")
    st.stop()

with st.sidebar:
    st.subheader("About this application")
    st.write("Hybrid retrieval combines FAISS semantic search and BM25 keyword search.")
    st.write("The answer is generated from retrieved passages and includes source page numbers.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message.get("role", "assistant")):
        content = message.get("content", "")
        st.markdown(content)
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"**Page {source['page']}** — {source['preview']}")

question = st.chat_input("Ask a question about the summit report...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the report..."):
                result = rag({"question": question})
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Sources"):
                    for source in result["sources"]:
                        st.markdown(f"**Page {source['page']}** — {source['preview']}")
            st.session_state.messages.append({"role": "assistant", **result})
        except Exception as exc:
            st.error(f"Question processing failed: {exc}")
