import os
import streamlit as st
from graph import run_graph

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

st.set_page_config(page_title="F1 AI Analyst", layout="wide")

st.title("F1 AI Analyst")
st.write("Ask about regulations, next race, or driver standings.")

question = st.text_area("Your question")

if st.button("Send"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Planning and executing..."):
            try:
                state = run_graph(question)

                st.subheader("Metadata")
                st.json(state["metadata"])

                st.subheader("Plan")
                st.json(state["plan"])

                st.subheader("Step results")
                for result in state["step_results"]:
                    with st.expander(f"Step {result['step']} — {result['action']}"):
                        st.write(result["output"])

                st.subheader("Final answer")
                st.write(state["final_answer"])

                if state["sources"]:
                    st.subheader("RAG sources")
                    for i, doc in enumerate(state["sources"], start=1):
                        source = doc.metadata.get("source_file", "unknown source")
                        page = doc.metadata.get("page", "unknown page")
                        chunk_id = doc.metadata.get("chunk_id", "unknown chunk")

                        with st.expander(f"Source {i} — {source} — page {page} — {chunk_id}"):
                            st.write(doc.page_content)

            except Exception as e:
                st.error(f"Error: {e}")