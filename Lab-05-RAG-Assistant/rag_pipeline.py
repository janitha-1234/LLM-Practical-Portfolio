from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

DB_DIR = "chroma_db"
EMBED_MODEL = "qwen3-embedding:0.6b"
LLM_MODEL = "llama3.2:3b"

embeddings = OllamaEmbeddings(model=EMBED_MODEL)
vector_store = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

llm = ChatOllama(model=LLM_MODEL, temperature=0.2)

prompt = ChatPromptTemplate.from_template(
    """You are a helpful University AI Assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say that the provided university documents do not contain that information.

Context:
{context}

Question: {question}
Answer:"""
)

def ask_rag(question: str) -> str:
    docs = retriever.invoke(question)
    context = "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}, Page: {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content

if __name__ == "__main__":
    while True:
        query = input("\nAsk a university question (or exit): ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        print("\nAnswer:", ask_rag(query))