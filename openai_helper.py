from dotenv import load_dotenv
import os

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
openai_base_url = os.getenv("OPENAI_BASE_URL")



def validate_openai_config():
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    if not openai_base_url:
        raise ValueError("OPENAI_BASE_URL is not set")