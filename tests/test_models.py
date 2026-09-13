import os
from dotenv import load_dotenv
from groq import Groq

# Load environment key from your existing .env file
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    print("Error: GROQ_API_KEY is missing from your .env file!")
else:
    # Initialize standard Groq client
    client = Groq(api_key=groq_api_key)

    # Fetch active models
    models = client.models.list()

    print("\n===========================================")
    print("      ACTIVE GROQ MODELS FOR YOUR KEY      ")
    print("===========================================")
    for model in models.data:
        print(f"  • {model.id}")
    print("===========================================\n")