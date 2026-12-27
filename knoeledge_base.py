from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma


def create_vector_store(chunks, collection_name):
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4"
    )

    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=".data/chroma"
    )

    for i in range(0, len(chunks), 10):
        batch = chunks[i:i + 10]
        vector_store.add_documents(batch)

    return vector_store