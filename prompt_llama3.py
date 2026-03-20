import requests

def prompt_llama3(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "llama3", "prompt": prompt, "stream": False},
    )

    answer = response.json()["response"]
    return answer
