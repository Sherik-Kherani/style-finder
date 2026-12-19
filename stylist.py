"""Optional RAG step: a vision LLM gives advice grounded in the retrieved items.

Works with any OpenAI-compatible endpoint. Set LLM_BASE_URL, LLM_MODEL and,
for hosted services, LLM_API_KEY.
"""
import base64
import io
import os

import requests

from engine import load_image


def build_prompt(question, matches):
    items = "\n".join(
        f"{n}. {r.productDisplayName} | colour: {r.baseColour or '?'} | type: {r.articleType or '?'}"
        for n, r in enumerate(matches.itertuples(), 1))
    return (
        "You are a fashion stylist. Recommend only from the catalogue matches below and "
        "refer to them by number. Do not invent products, brands or prices. If none fit, say so.\n\n"
        f"Shopper's request: {question or 'Find a look like my photo.'}\n\n"
        f"Catalogue matches:\n{items}\n\n"
        "In under 150 words: describe the look, pick the best 3 and say how to wear them.")


def advise(question, matches, image=None):
    base, model = os.getenv("LLM_BASE_URL"), os.getenv("LLM_MODEL")
    if not (base and model):
        return "AI stylist is off. Set LLM_BASE_URL and LLM_MODEL (see README) to turn it on."
    content = [{"type": "text", "text": build_prompt(question, matches)}]
    if image is not None:
        img = load_image(image)
        img.thumbnail((768, 768))
        buf = io.BytesIO()
        img.save(buf, "JPEG")
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    key = os.getenv("LLM_API_KEY")
    try:
        res = requests.post(
            base.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}"} if key else {},
            json={"model": model, "messages": [{"role": "user", "content": content}]},
            timeout=180)
        res.raise_for_status()
        return res.json()["choices"][0]["message"]["content"]
    except (requests.RequestException, KeyError, ValueError) as e:
        return f"Stylist unavailable: {e}"
