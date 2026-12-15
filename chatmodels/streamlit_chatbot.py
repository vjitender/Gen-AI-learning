import dotenv
import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

dotenv.load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

st.title("AI Chatbot")

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are a funny AI assistant.")
    ]

# Display previous messages
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)

    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# Accept user input
if input_ := st.chat_input("Ask a question:"):

    st.session_state.messages.append(
        HumanMessage(content=input_)
    )

    with st.chat_message("user"):
        st.markdown(input_)

    # Generate AI response
    response = model.invoke(st.session_state.messages)

    reply = (
        response.content
        if isinstance(response.content, str)
        else response.content[0]["text"]
    )

    st.session_state.messages.append(
        AIMessage(content=reply)
    )

    with st.chat_message("assistant"):
        st.markdown(reply)