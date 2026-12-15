from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma


load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector_store = Chroma(persist_directory="chroma_db", embedding_function=embedding_model)
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "lambda_mult": 0.5,
        "fetch_k": 10
    }
)

# prompt template for the chat model
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that provides information about cricket. If you don't know the answer, please say 'I don't know the answer.'"),
    ("human", "context: {context}\n\nQuestion: {question}")
])

print("Vector store and retriever initialized successfully.")
print("Ready to answer questions about cricket. Press exit or quit to exit.")

while True:
    question = input("Enter your question about cricket: ")
    if question.lower() in ["exit", "quit"]:
        print("Exiting the program.")
        break

    # Retrieve relevant documents based on the question
    relevant_docs = retriever.invoke(question)

    # Format the context from the relevant documents
    context = "\n".join([doc.page_content for doc in relevant_docs])

    # Create the prompt with the context and question
    prompt = prompt_template.format(context=context, question=question)

    # Get the response from the language model
    response = llm.invoke(prompt)

    print("Answer:", response.content_blocks[0]["text"], "\n")