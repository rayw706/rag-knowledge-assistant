def get_relevant_chunks(vectorstore, query: str, k: int = 3):
    results = vectorstore.similarity_search(query, k=k)
    print(f"🔍 Found {len(results)} relevant chunks for: '{query}'")
    return results