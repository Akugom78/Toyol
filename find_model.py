import os
import codecs
from openai import OpenAI

secrets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")

with codecs.open(secrets_path, 'r', encoding='utf-8-sig') as f:
    content = f.read()

secrets = {}
for line in content.split('\n'):
    line = line.strip()
    if line and not line.startswith('#') and '=' in line:
        key, value = line.split('=', 1)
        secrets[key.strip()] = value.strip().strip('"').strip("'")

api_key = secrets.get('QWEN_API_KEY')
base_url = secrets.get('QWEN_BASE_URL')

print(f"Testing API Key: {api_key[:8]}...{api_key[-4:]}")
print(f"Base URL: {base_url}")
print("-" * 50)

# List of common Qwen model names to test
models_to_test = [
    "qwen-turbo",
    "qwen-plus",
    "qwen-max",
    "qwen-long",
    "qwen2.5-72b-instruct",
    "qwen2.5-32b-instruct",
    "qwen2-72b-instruct"
]

client = OpenAI(api_key=api_key, base_url=base_url)
found_model = None

for model in models_to_test:
    try:
        print(f"Testing: {model} ... ", end="", flush=True)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say OK"}],
            temperature=0.1,
            max_tokens=5
        )
        print("? SUCCESS!")
        found_model = model
        break # Stop testing once we find one that works
    except Exception as e:
        if "404" in str(e) or "not exist" in str(e):
            print("? Not found (404)")
        elif "403" in str(e) or "AccessDenied" in str(e):
            print("? Access Denied (403)")
        else:
            print(f"? Error: {str(e)[:50]}")

print("-" * 50)
if found_model:
    print(f"?? FOUND IT! Your working model name is: '{found_model}'")
    print(f"Please update your .streamlit/secrets.toml to use: QWEN_MODEL_NAME = \"{found_model}\"")
else:
    print("? None of the tested models worked.")
    print("Please check with your API provider for the exact model name assigned to your key.")
