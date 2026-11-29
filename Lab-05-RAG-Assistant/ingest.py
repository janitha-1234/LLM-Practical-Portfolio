import os
import glob
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_DIR = "data"
DB_DIR = "chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"

def ingest_pdfs():
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{DATA_DIR}/'. Please add at least one PDF and retry.")
        return

    all_docs = []
    for pdf_path in pdf_files:
        print(f"Loading: {pdf_path}")
        loader = PyMuPDFLoader(pdf_path)
        all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)
    print(f"Split {len(all_docs)} pages into {len(chunks)} chunks.")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )
    print(f"Successfully stored {len(chunks)} chunks in '{DB_DIR}/'.")

if __name__ == "__main__":
    ingest_pdfs()