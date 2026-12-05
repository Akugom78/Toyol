import os
import codecs
from openai import OpenAI

secrets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")

print(f"1. Locating secrets file at: {secrets_path}")

if not os.path.exists(secrets_path):
    print("   Creating new secrets.toml file...")
    os.makedirs(os.path.dirname(secrets_path), exist_ok=True)
    with open(secrets_path, 'w', encoding='utf-8') as f:
        f.write('QWEN_API_KEY = "YOUR_KEY_HERE"\n')
        f.write('QWEN_BASE_URL = "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"\n')
        f.write('QWEN_MODEL_NAME = "qwen-plus"\n')
        f.write('HUGGINGFACE_TOKEN = "YOUR_TOKEN_HERE"\n')
    print("   Please open .streamlit/secrets.toml, add your real keys, and run this script again.")
    exit()

# Read with utf-8-sig to automatically strip the \ufeff BOM if it exists
print("2. Reading and cleaning file (removing hidden BOM characters)...")
with codecs.open(secrets_path, 'r', encoding='utf-8-sig') as f:
    content = f.read()

secrets = {}
for line in content.split('\n'):
    line = line.strip()
    if line and not line.startswith('#') and '=' in line:
        key, value = line.split('=', 1)
        secrets[key.strip()] = value.strip().strip('"').strip("'")

# Rewrite the file cleanly without BOM
print("3. Saving file cleanly as standard UTF-8 (no BOM)...")
with open(secrets_path, 'w', encoding='utf-8') as f:
    for key, value in secrets.items():
        f.write(f'{key} = "{value}"\n')

api_key = secrets.get('QWEN_API_KEY')
base_url = secrets.get('QWEN_BASE_URL')
model_name = secrets.get('QWEN_MODEL_NAME', 'qwen-plus')

if not api_key or api_key == "YOUR_KEY_HERE":
    print("\n? ERROR: QWEN_API_KEY is still missing or says 'YOUR_KEY_HERE'")
    print("Please open .streamlit/secrets.toml, paste your real API key, and run this script again.")
    exit()

print(f"\n4. Testing API Connection...")
print(f"   Base URL: {base_url}")
print(f"   Model: {model_name}")
print(f"   API Key: {api_key[:8]}...{api_key[-4:]}")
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
    print("?? SUCCESS!")
    print(f"Response: {response.choices[0].message.content}")
except Exception as e:
    print("? FAILED!")
    print(f"Error: {e}")
