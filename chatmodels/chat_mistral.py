import dotenv
from langchain_mistralai import ChatMistralAI

dotenv.load_dotenv()

model = ChatMistralAI(model="mistral-small-2506")

response = model.invoke("Why do parrots talk?")

print(response)