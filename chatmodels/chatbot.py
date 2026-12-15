import dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

dotenv.load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

messages = [SystemMessage(content="You are a funny AI assistant.")]

print("Welcome to the chatbot! Type 'exit' to quit.")

while True:
    input_ = input("Ask a question: ")
    messages.append(HumanMessage(content=input_))
    if input_ == "exit":
        print(messages, "exiting...")
        break
    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content[0]['text']))
    print("Bot reply:", response.content[0]['text'])