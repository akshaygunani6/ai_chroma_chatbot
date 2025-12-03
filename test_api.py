# import config
# from factory import llm_client, LLM_MODEL_NAME

# print("Provider:", config.LLM_CONFIG["provider"])
# print("Model   :", LLM_MODEL_NAME)
# print("API key snippet:", config.LLM_CONFIG.get("api_key")[:8] if config.LLM_CONFIG.get("api_key") else None)

# # Try a tiny call
# resp = llm_client.chat.completions.create(
#     model=LLM_MODEL_NAME,
#     messages=[{"role": "user", "content": "Say hi"}],
#     max_tokens=5,
# )
# print(resp.choices[0].message.content)


# quick_test_fetch.py
from utils import fetch_page, fetch_page_fast_async
import asyncio

URL = "https://www.indmoney.com/mutual-funds/collection/high-return-mutual-funds"

print("Sync fetch (fetch_page):")
u, text = fetch_page(URL)
print("LEN:", len(text))

print("Async fast fetch (fetch_page_fast_async):")
print(asyncio.run(fetch_page_fast_async(URL)))