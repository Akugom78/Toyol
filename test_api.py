import os
from openai import OpenAI

secrets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")

print(f"Looking for secrets at: {secrets_path}")

if not os.path.exists(secrets_path):
    print("❌ ERROR: secrets.toml file not found!")
    print("Please create it in the .streamlit folder.")
    exit()

secrets = {}
with open(secrets_path, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            secrets[key.strip()] = value.strip().strip('"').strip("'")

api_key = secrets.get('QWEN_API_KEY')
base_url = secrets.get('QWEN_BASE_URL')
model_name = secrets.get('QWEN_MODEL_NAME', 'qwen-plus')

if not api_key:
    print("❌ ERROR: QWEN_API_KEY is missing or empty in secrets.toml!")
    print("Current secrets found:", list(secrets.keys()))
    exit()

print(f"✅ Secrets loaded successfully!")
print(f"Base URL: {base_url}")
print(f"Model: {model_name}")
print(f"API Key: {api_key[:10]}...{api_key[-4:]}")
print("-" * 40)

try:
    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'API connection successful!' in one sentence."}
        ],
        temperature=0.1
    )
    print("🎉 SUCCESS!")
    print(f"Response: {response.choices[0].message.content}")
except Exception as e:
    print("❌ FAILED!")
    print(f"Error: {e}")
