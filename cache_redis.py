# cache_redis.py
import redis
import json
import hashlib
from typing import Optional

# ⚙️ Configure your Redis connection here
# (You can also load this from .env)
REDIS_URL = "redis://localhost:6379/0"

r = redis.from_url(REDIS_URL, decode_responses=True)

# Default Time-To-Live (TTL)
ANSWER_TTL = 60 * 60 * 24  # 24 hours
URL_TTL = 60 * 60 * 24     # 24 hours


# 🧩 Helpers for key generation
def _q_key(query: str) -> str:
    return f"ans:{hashlib.md5(query.strip().lower().encode()).hexdigest()}"


def _url_key(url: str) -> str:
    return f"url:{hashlib.md5(url.encode()).hexdigest()}"


# 🧠 Answer-level cache (query → full assistant answer)
def cache_get_answer(query: str) -> Optional[str]:
    key = _q_key(query)
    value = r.get(key)
    print(f"[REDIS] Cache lookup for key={key} => {'HIT' if value else 'MISS'}")
    return value
    


def cache_set_answer(query: str, answer: str, ttl=ANSWER_TTL):
    key = _q_key(query)
    r.setex(key, ttl, answer)
    print(f"[REDIS] Cached answer for key={key} (TTL={ttl}s)")


# 🌐 URL-level cache (url → cleaned page text + metadata)
def cache_get_url(url: str) -> Optional[tuple[str, dict]]:
    key = _url_key(url)
    data = r.get(key)
    if not data:
        return None
    try:
        obj = json.loads(data)
        return obj.get("text"), obj.get("meta", {})
    except Exception:
        return None


def cache_set_url(url: str, text: str, meta: dict = None, ttl=URL_TTL):
    key = _url_key(url)
    payload = json.dumps({"text": text, "meta": meta or {}})
    r.setex(key, ttl, payload)
