
import hashlib
import streamlit as st

from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🏏"
)

st.title("🏏 Cricket RAG Chatbot")

# Initialize models
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Initialize persistent vector database
vector_store = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# Sidebar: Document upload
with st.sidebar:
    st.header("Your Documents")

    uploaded_file = st.file_uploader(
        "Upload a PDF document",
        type=["pdf"]
    )

    if uploaded_file and st.button("Process Document"):
        try:
            with st.spinner("Processing document..."):

                # Generate unique ID for the PDF
                file_id = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                # Extract PDF content
                reader = PdfReader(uploaded_file)

                documents = [
                    Document(
                        page_content=page.extract_text() or "",
                        metadata={
                            "source": uploaded_file.name,
                            "page": i + 1,
                            "file_id": file_id
                        }
                    )
                    for i, page in enumerate(reader.pages)
                ]

                # Split documents into chunks
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(documents)

                if chunks:
                    # Generate unique IDs for chunks
                    ids = [
                        f"{file_id}_{i}"
                        for i in range(len(chunks))
                    ]

                    existing_ids = set(
                        vector_store.get(
                            where={"file_id": file_id},
                            include=[]
                        )["ids"]
                    )

                    new_chunks = [
                        (chunk, chunk_id)
                        for chunk, chunk_id in zip(chunks, ids)
                        if chunk_id not in existing_ids
                    ]

                    if new_chunks:
                        vector_store.add_documents(
                            documents=[c for c, _ in new_chunks],
                            ids=[i for _, i in new_chunks]
                        )

                        st.success("Document indexed successfully!")
                    else:
                        st.info("Document is already indexed.")
                else:
                    st.warning("No text found in the PDF.")

        except Exception as e:
            st.error(f"Document processing failed: {e}")

    if st.button("Clear Chat"):
        st.session_state.messages = []

# Initialize retriever
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult": 0.5,
        "fetch_k": 10
    }
)

# Prompt template
prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful document-based assistant.

        Answer questions using only the provided context.
        If the context does not contain the answer,
        say "I don't know the answer."

        Explain answers in simple English.
        """
    ),
    (
        "human",
        "Context: {context}\n\nQuestion: {question}"
    )
])

# Create chain
chain = prompt_template | llm | StrOutputParser()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Accept user question
if question := st.chat_input("Ask your question..."):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):

                # Retrieve relevant chunks
                relevant_docs = retriever.invoke(question)

                context = "\n\n".join(
                    doc.page_content for doc in relevant_docs
                )

                # Generate response
                if context.strip():
                    response = chain.invoke({
                        "context": context,
                        "question": question
                    })
                else:
                    response = "No relevant information found."

                st.markdown(response)

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": response
            })

        except Exception as e:
            st.error(f"Something went wrong: {e}")
