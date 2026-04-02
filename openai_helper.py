from dotenv import load_dotenv
import os
import requests

load_dotenv()

openai_api_key = os.getenv("OPENAI_API_KEY")
openai_base_url = os.getenv("OPENAI_BASE_URL")



def validate_openai_config():
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set")
    if not openai_base_url:
        raise ValueError("OPENAI_BASE_URL is not set")
    
def chat_request(system_prompt: str, user_prompt: str) -> str:
    validate_openai_config()

    url = f"{openai_base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {openai_api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "openai.gpt-5-mini",
        "messages": [
            {"role": "system", "content": system_prompt.strip()},
            {
                "role": "user",
                "content": user_prompt.strip(),
            },
        ],
        "max_completion_tokens": 250,
        "temperature": 0,
    }
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    data = response.json()
    return data["choices"][0]["message"]["content"]