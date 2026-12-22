from pathlib import Path
import json
import urllib.error
import urllib.request

config = {}
for line in (Path(__file__).parent / ".env").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        config[key.strip()] = value.strip()

base_url = config.get("XAI_BASE_URL", "https://api.x.ai/v1").rstrip("/")
api_key = config.get("XAI_API_KEY", "")

checks = [
    ("models", "GET", None),
    (
        "chat",
        "POST",
        json.dumps({
            "model": config.get("XAI_MODEL", "grok-4.3"),
            "messages": [{"role": "user", "content": "Xin chao"}],
            "max_tokens": 120,
            "reasoning_effort": "low",
        }).encode("utf-8"),
    ),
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
        with urllib.request.urlopen(request, timeout=20) as response:
            body = response.read().decode("utf-8", "ignore")
            print(name, response.status, body[:1000])
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "ignore")
        print(name, exc.code, body[:1000])
    except Exception as exc:
        print(name, "ERROR", repr(exc))
