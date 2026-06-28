from src.ingest import load_and_split_documents
from src.embeddings import build_vectorstore
from src.retriever import get_relevant_chunks
from src.chatbot import generate_answer

def main():
    print("🚀 Starting RAG Knowledge Assistant...\n")
    chunks = load_and_split_documents("data/sample_docs")
    vectorstore = build_vectorstore(chunks)
    print("\n💬 Ask me anything about the company documents!")
    print("Type 'quit' to exit.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() == "quit":
            print("Goodbye! 👋")
            break
        if not query:
            continue
        relevant_chunks = get_relevant_chunks(vectorstore, query)
        answer = generate_answer(query, relevant_chunks)
        print(f"\n🤖 Assistant: {answer}\n")

if __name__ == "__main__":
    main()
