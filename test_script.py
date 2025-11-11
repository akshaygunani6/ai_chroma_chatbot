# import requests

# API_KEY = "AIzaSyBQp7Gz91tXVH4n1k3TWjjXjRIk8_Mxe6w"
# CX = "e7ba58d9423dc4149"
# query = "Mega We Care CEO"

# url = f"https://www.googleapis.com/customsearch/v1?q={query}&cx={CX}&key={API_KEY}"
# resp = requests.get(url)
# print(resp.status_code)
# print(resp.json().get("items", []))


# whether this google search api is working or not

# import os, requests, json
# from dotenv import load_dotenv
# load_dotenv()
# k = os.getenv("GOOGLE_API_KEY")
# cx = os.getenv("CUSTOM_GOOGLE_CX")
# q = "Vivek dhawan age of mega we care?"
# url = f"https://www.googleapis.com/customsearch/v1?q={q}&cx={cx}&key={k}&num=5"
# r = requests.get(url, timeout=15)
# print(r.status_code, r.text[:2000])
# data = r.json()
# print("items:", [i.get("link") for i in data.get("items", [])]) 


