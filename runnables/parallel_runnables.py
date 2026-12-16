from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.9, max_tokens=500)

code_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI code assistant that generates code snippets in {language}."),
    ("user", "{text}"),
])

code_explanation_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI code assistant that explains code snippets in simple terms."),
    ("user", "{text}"),
])

parser = StrOutputParser()

user_input = "Write a Python function that takes a list of numbers and returns the sum of the even numbers in the list."

chain = {
    "code_generation": RunnableLambda(lambda x: x["code_generation"]) | code_prompt | llm | parser,
    "code_explanation": RunnableLambda(lambda x: x["code_explanation"]) | code_explanation_prompt | llm | parser
}

result = RunnableParallel(chain).invoke({
    "code_generation": {
        "language": "Python",
        "text": user_input
    },
    "code_explanation": {
        "text": user_input
    }
})
print(result, "------")