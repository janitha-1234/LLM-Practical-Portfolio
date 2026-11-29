import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = "chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

st.set_page_config(page_title="University AI Assistant", page_icon="🎓")
st.title("🎓 University AI Assistant")
st.caption("Ask questions based on university documents or upload your own PDFs")

@st.cache_resource
def get_resources():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    llm = ChatOllama(model=LLM_MODEL, temperature=0.2)
    return vector_store, llm

vector_store, llm = get_resources()

# Sidebar: Upload additional PDFs on the fly
with st.sidebar:
    st.header("📄 Upload University PDFs")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Process & Add to Knowledge Base") and uploaded_files:
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        total_chunks = 0
        with st.spinner("Indexing uploaded PDFs..."):
            for uploaded in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name
                try:
                    docs = PyMuPDFLoader(tmp_path).load()
                    for d in docs:
                        d.metadata["source"] = uploaded.name
                    chunks = splitter.split_documents(docs)
                    vector_store.add_documents(chunks)
                    total_chunks += len(chunks)
                finally:
                    os.remove(tmp_path)
        st.success(f"Added {total_chunks} chunks from {len(uploaded_files)} PDF(s)!")

prompt = ChatPromptTemplate.from_template(
    """You are a helpful University AI Assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, clearly state that it is not found in the uploaded documents.

Context:
{context}

Question: {question}
Answer:"""
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("Ask your university question..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            docs = vector_store.as_retriever(search_kwargs={"k": 4}).invoke(user_query)
            context = "\n\n".join(
                f"[Source: {d.metadata.get('source', 'unknown')}, Page: {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
                for d in docs
            )
            response = (prompt | llm).invoke({"context": context, "question": user_query}).content
            st.markdown(response)
            if docs:
                sources = sorted({os.path.basename(d.metadata.get("source", "unknown")) for d in docs})
                st.caption("Sources: " + ", ".join(sources))

    st.session_state.messages.append({"role": "assistant", "content": response})