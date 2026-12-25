from pathlib import Path
import json
import urllib.error
import urllib.request

config = {}
env_file = Path(__file__).parent / ".env"
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip()

base_url = config.get("XAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").rstrip("/")
api_key = config.get("XAI_API_KEY") or config.get("GEMINI_API_KEY", "")
model = config.get("XAI_MODEL", "gemini-3.5-flash-lite")

payload_obj = {
    "model": model,
    "messages": [{"role": "user", "content": "Xin chào, hãy trả lời ngắn gọn bằng tiếng Việt bạn là mô hình gì."}],
    "max_tokens": 400,
}
if "api.x.ai" in base_url.lower() or "api.groq.com" in base_url.lower():
    payload_obj["reasoning_effort"] = "low"

checks = [
    ("models", "GET", None),
    ("chat", "POST", json.dumps(payload_obj).encode("utf-8")),
]

for name, method, data in checks:
    path = "/models" if name == "models" else "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "CreditXAI/1.0",
    }
    request = urllib.request.Request(base_url + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8", "ignore")
            print(name, response.status, body[:1000])
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "ignore")
        print(name, exc.code, body[:1000])
    except Exception as exc:
        print(name, "ERROR", repr(exc))
