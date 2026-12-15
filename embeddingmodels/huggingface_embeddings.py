from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

texts = [
    "I love programming in Python.",
    "Machine learning is fascinating.",
    "Natural language processing is a subfield of AI.",
]

model_embeddings = embeddings.embed_documents(texts)
print(model_embeddings)