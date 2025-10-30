from fastapi import FastAPI, Request, Form
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import requests
import json
import os
import uvicorn
from dotenv import load_dotenv
load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

HF_API_URL = "https://router.huggingface.co/v1/chat/completions"
HF_HEADERS = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}

class HFChatbot:
    def __init__(self):
        self.chat_history = self.load_chat_history()

    def load_chat_history(self):
        if os.path.exists("chat_history.json"):
            with open("chat_history.json", "r", encoding="utf-8") as file:
                return json.load(file)
        return []

    def save_chat_history(self):
        with open("chat_history.json", "w", encoding="utf-8") as file:
            json.dump(self.chat_history, file, ensure_ascii=False, indent=2)

    def query_huggingface(self, messages):
        payload = {
            "model": "meta-llama/Meta-Llama-3-8B-Instruct",
            "messages": messages
        }
        try:
            response = requests.post(
                HF_API_URL,
                headers=HF_HEADERS,
                json=payload,
                timeout=60
            )
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"❌ Error contacting Hugging Face API: {e}")
            return "Error: Unable to contact Hugging Face API."

    def chat(self, user_input):
        self.chat_history.append({"role": "user", "content": user_input})

        messages = [{"role": entry["role"], "content": entry["content"]} for entry in self.chat_history]

        print(f"🟢 Sending to Hugging Face model: {messages[-1]}")

        response_text = self.query_huggingface(messages)

        self.chat_history.append({"role": "assistant", "content": response_text})
        self.save_chat_history()

        return response_text


@app.get('/')
def index(request: Request):
    chatbot = HFChatbot()
    chat_history = chatbot.chat_history
    return templates.TemplateResponse('index.html', {'request': request, 'chat_history': chat_history})


@app.post('/chat')
async def handle_chat(user_input: str = Form(...)):
    print(f"🟢 Received user input: {user_input}")
    chatbot = HFChatbot()
    response = chatbot.chat(user_input)
    return JSONResponse({'response': response})


if __name__ == '__main__':
    uvicorn.run(app, host="localhost", port=9000)
