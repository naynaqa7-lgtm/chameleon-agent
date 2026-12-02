"""
Standalone RAG retrieval demo.

Loads documents from data/, builds a FAISS index, then lets you query it
to see which chunks are retrieved for any question.
"""
from rag_system import RAGSystem


def main():
    rag = RAGSystem()
    rag.load_documents('data/')
    rag.build_index()

    print("RAG retrieval demo ready. Type 'exit' to quit.\n")

    while True:
        query = input("Query: ").strip()
        if not query:
            continue
        if query.lower() in ('exit', 'quit'):
            break

        docs = rag.retrieve(query)

        if not docs:
            print("No relevant documents found.\n")
            continue

        print(f"\nTop {len(docs)} retrieved chunks:\n")
        for i, doc in enumerate(docs, 1):
            snippet = doc[:300] + ('...' if len(doc) > 300 else '')
            print(f"[{i}] {snippet}\n")


if __name__ == "__main__":
    main()
