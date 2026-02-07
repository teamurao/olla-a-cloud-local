import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from ollama import Client, chat

CFG = Path(__file__).with_name("config.json")
OLLAMA_CFG = Path(__file__).with_name("ollama.yaml")
load_dotenv()

def read_ollama_model() -> str | None:
    if not OLLAMA_CFG.exists():
        return None
    for line in OLLAMA_CFG.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("model:"):
            return stripped.split(":", 1)[1].strip() or None
    return None


def ask(prompt: str) -> tuple[str, dict]:
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    provider = cfg["provider"]
    t0 = time.perf_counter()

    if provider == "local":
        client = Client(host=cfg["local"]["base_url"])
        messages = [{"role": "user", "content": prompt}]
        response = client.chat(model=cfg["local"]["model"], messages=messages)
        text = response.message.content
        model = cfg["local"]["model"]
    else:
        cloud_model = read_ollama_model() or cfg["cloud"]["model"]
        messages = [{"role": "user", "content": prompt}]
        response = chat(model=cloud_model, messages=messages)
        text = response.message.content
        model = cloud_model

    return text, {"provider": provider, "model": model, "latency": round(time.perf_counter() - t0, 3)}


if __name__ == "__main__":
    prompt = os.environ.get("PROMPT", "Коротко объясни разницу между CPU и GPU.")
    text, meta = ask(prompt)
    print("Ответ:", text)
    print("Метаданные:", meta)
