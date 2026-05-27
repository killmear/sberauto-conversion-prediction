import json
import requests

with open("examples/sample_request.json", "r", encoding="utf-8") as f:
    payload = json.load(f)

response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
print(response.status_code)
print(response.json())
