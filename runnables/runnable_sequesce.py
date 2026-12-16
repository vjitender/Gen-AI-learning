from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.9, max_tokens=500)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {input_language} to {output_language}."),
    ("user", "{text}"),
])

parser = StrOutputParser()

user_input = "Hello, how are you?"

chain = prompt | llm | parser

result = chain.invoke({
    "input_language": "English",
    "output_language": "Spanish",
    "text": user_input,
})
print(result, "------")