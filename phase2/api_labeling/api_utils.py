import os

import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Mistral API endpoint
MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"  # Example endpoint
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")


def send_single(payload, provider):
    """
    Send a single labeling request to the Mistral API.
    Returns a dict with 'label' and 'label_canonical'.
    """
    if provider != "mistral":
        raise ValueError("Only 'mistral' provider is supported.")

    if not MISTRAL_API_KEY:
        return {
            "label": "ERROR: MISTRAL_API_KEY not set in environment",
            "label_canonical": "ERROR",
        }

    headers = {
        "Authorization": f"Bearer {MISTRAL_API_KEY}",
        "Content-Type": "application/json",
    }

    # Build the prompt for Mistral
    system_prompt = payload["system_prompt"]
    responses_json = payload["responses"]

    mistral_payload = {
        "model": "mistral-large-latest",  # Replace with your model name
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": str(responses_json)},
        ],
        "temperature": 0.0,
        "max_tokens": 16,
    }

    import time

    max_retries = 5
    backoff = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                MISTRAL_API_URL, json=mistral_payload, headers=headers
            )
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_time = float(retry_after) if retry_after else backoff**attempt
                time.sleep(wait_time)
                continue
            response.raise_for_status()
            result = response.json()
            label = result["choices"][0]["message"]["content"].strip()
            return {"label": label, "label_canonical": label}
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                wait_time = float(retry_after) if retry_after else backoff**attempt
                time.sleep(wait_time)
                continue
            return {"label": f"ERROR: {e}", "label_canonical": "ERROR"}
        except Exception as e:
            return {"label": f"ERROR: {e}", "label_canonical": "ERROR"}
