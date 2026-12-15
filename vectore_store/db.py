from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter, RecursiveCharacterTextSplitter


from dotenv import load_dotenv


load_dotenv()


data_path = "/Users/jitender/Downloads/Cricket_Expanded_Handbook.pdf"
documents = PyPDFLoader(data_path).load()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

text_chunks = text_splitter.split_documents(documents)

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

similar_documents = vector_store.similarity_search("cricket", k=3)

retriever = vector_store.as_retriever()
docs = retriever.invoke("cricket")