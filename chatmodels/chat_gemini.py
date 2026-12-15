import dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

dotenv.load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

response = model.invoke("Why do parrots talk?")

print(response)