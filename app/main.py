import os
import streamlit as st

from app.config import DOCUMENTS_DIR
from app.rag.ingest import ingest_documents
from app.agents.rag_agent import ask_agent


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="SDG 8 Career & Role Clarity Assistant",
    page_icon="💼",
    layout="wide"
)


# --------------------------------------------------
# Application Header
# --------------------------------------------------

st.title("SDG 8 Career & Role Clarity Assistant")

st.write(
    "Upload job descriptions, role guides, or skill frameworks to decode "
    "ambiguous job titles—and separate **core daily skills** from "
    "**preferred recruitment filters**."
)


# --------------------------------------------------
# Sidebar - Document Upload
# --------------------------------------------------

with st.sidebar:

    st.header("Job & Skill Knowledge Base")

    st.caption(
        "Upload PDFs such as job descriptions, company role guides, "
        "alumni reports, or industry skill frameworks."
    )

    uploaded_files = st.file_uploader(
        "Upload Job Descriptions / Role Guides (PDF)",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        if st.button("Process Job Documents", use_container_width=True):

            os.makedirs(DOCUMENTS_DIR, exist_ok=True)
            progress = st.progress(0)

            for index, uploaded_file in enumerate(uploaded_files):
                file_path = os.path.join(DOCUMENTS_DIR, uploaded_file.name)

                with open(file_path, "wb") as file:
                    file.write(uploaded_file.getbuffer())

                progress.progress((index + 1) / len(uploaded_files))

            with st.spinner("Indexing job documents..."):
                count = ingest_documents()

            st.success(f"Knowledge base updated with {count} chunks.")

    st.divider()

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --------------------------------------------------
# Chat History
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Display Previous Messages
# --------------------------------------------------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# Chat Input
# --------------------------------------------------

question = st.chat_input(
    "Ask about a job title, compare daily vs. preferred skills, or paste a job description..."
)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("assistant"):
        with st.spinner("Analyzing role and skills..."):
            try:
                answer = ask_agent(question)
                st.markdown(answer)
            except Exception as error:
                answer = "Something went wrong while analyzing your career question."
                st.error(f"{answer}\n\nError: {error}")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )