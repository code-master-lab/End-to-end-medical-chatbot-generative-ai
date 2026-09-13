import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# Load model from environment or code default
MODEL_NAME = "openai/gpt-oss-120b"

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model=MODEL_NAME,
    temperature=0.3
)

# Invoke the model directly
response = llm.invoke("Hello, respond with 'System OK'.")

print("\n==================================================")
print(f" TEXT RESPONSE  : {response.content}")
print(f" ACTUAL MODEL   : {response.response_metadata.get('model_name')}")
print(f" TOKEN USAGE    : {response.response_metadata.get('token_usage')}")
print("==================================================\n")