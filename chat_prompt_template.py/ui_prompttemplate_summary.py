import dotenv
import streamlit as st

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

dotenv.load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a professional movie summarizer.
        Summarize the given movie description in 3-4 lines.
        Use simple English.
        Do not add information outside the provided description."""
    ),
    (
        "human",
        "Movie description: {movie}"
    )
])

st.title("🎬 Movie Summarizer")

user_input = st.text_area(
    "Enter a movie description:",
    height=250
)

if st.button("Generate Summary"):
    if user_input.strip():
        with st.spinner("Generating summary..."):
            response = model.invoke(
                prompt.format_prompt(movie=user_input)
            )

            st.subheader("Movie Summary")
            st.write(response.text)
    else:
        st.warning("Please enter a movie description.")