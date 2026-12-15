import dotenv
from langchain.chat_models import init_chat_model

dotenv.load_dotenv()

model = init_chat_model("gpt-6-luna")

response = model.invoke("I'm looking for a new laptop. Can you recommend one for me? I need something that is good for gaming and has a long battery life. Please response in 2 lines only")

print(response.content)