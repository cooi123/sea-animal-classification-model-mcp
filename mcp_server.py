"""
MCP server — Sea Animal Classifier
Exposes one tool: classify_sea_animal(image_url)

Run:
    pip install mcp requests pillow numpy
    python mcp_server.py

Required environment variables:
    IBM_API_KEY              — IBM Cloud IAM API key
    WATSONX_URL              — e.g. https://us-south.ml.cloud.ibm.com
    MODEL_URL                — e.g. https://au-syd.ml.cloud.ibm.com/ml/v4/deployments/e590fba7-04be-43dd-8afc-9c0030bff1d7/predictions?version=2021-05-01
"""

import io
import os
import time
import threading

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import requests
from PIL import Image
from mcp.server.fastmcp import FastMCP

# ── Credentials (from environment) ───────────────────────────────────────────
IBM_API_KEY   = os.environ.get("IBM_API_KEY", "")
WATSONX_URL   = os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com")
MODEL_URL     = os.environ.get("MODEL_URL", "https://au-syd.ml.cloud.ibm.com/ml/v4/deployments/e590fba7-04be-43dd-8afc-9c0030bff1d7/predictions?version=2021-05-01")

IMG_SIZE      = (224, 224)
IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"

CLASS_NAMES = [
    "Clams", "Corals", "Crabs", "Dolphin", "Eel",
    "Fish", "Jelly Fish", "Lobster", "Nudibranchs", "Octopus",
    "Penguin", "Puffers", "Rays", "Sea Otter", "Sea Urchins",
    "Seahorse", "Seal", "Shrimp", "Squid", "Starfish",
    "Turtle Tortoise", "Whale",
]

# ── IAM token cache ───────────────────────────────────────────────────────────
_token_cache: dict = {"access_token": "", "expires_at": 0.0}
_token_lock = threading.Lock()


def _get_iam_token() -> str:
    with _token_lock:
        if time.time() < _token_cache["expires_at"] - 300:
            return _token_cache["access_token"]
        if not IBM_API_KEY:
            raise ValueError("IBM_API_KEY environment variable is not set.")
        resp = requests.post(
            IAM_TOKEN_URL,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": IBM_API_KEY},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        _token_cache["access_token"] = data["access_token"]
        _token_cache["expires_at"]   = time.time() + data.get("expires_in", 3600)
        return _token_cache["access_token"]


def _preprocess(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(IMG_SIZE)
    return np.array(img, dtype=np.float32) / 255.0   # (224, 224, 3)


def _score(image_array: np.ndarray) -> np.ndarray:
    url = MODEL_URL
    resp = requests.post(
        url,
        json={"input_data": [{"values": [image_array.tolist()]}]},
        headers={"Authorization": f"Bearer {_get_iam_token()}", "Content-Type": "application/json"},
        timeout=30,
    )
    resp.raise_for_status()
    return np.array(resp.json()["predictions"][0]["values"][0], dtype=np.float32)


# ── MCP server ────────────────────────────────────────────────────────────────
mcp = FastMCP(
    name="sea-animal-classifier",
    instructions=(
        "Use classify_sea_animal to identify the sea animal in an image. "
        "Provide a publicly accessible image URL (JPEG or PNG). "
        "The tool returns the predicted class, confidence score, and top-5 alternatives."
    ),
)


@mcp.tool()
def classify_sea_animal(image_url: str) -> dict:
    """
    Identify the sea animal shown in an image.

    Args:
        image_url: A publicly accessible URL pointing to a JPEG or PNG image.

    Returns:
        A dict with:
        - predicted_class (str): the most likely sea animal
        - confidence (float): confidence score between 0 and 1
        - top5 (list): top-5 predictions each with 'class' and 'confidence'
    """
    img_resp = requests.get(image_url, timeout=15)
    img_resp.raise_for_status()

    image_array = _preprocess(img_resp.content)
    probs       = _score(image_array)

    top5_idx = probs.argsort()[-5:][::-1]
    return {
        "predicted_class": CLASS_NAMES[top5_idx[0]],
        "confidence":      round(float(probs[top5_idx[0]]), 4),
        "top5": [
            {"class": CLASS_NAMES[i], "confidence": round(float(probs[i]), 4)}
            for i in top5_idx
        ],
    }

if __name__ == "__main__":
    # image_url = "https://cdn.britannica.com/34/240534-050-B8C4B11E/Porcupine-fish-Diodon-hystox.jpg"
    # result = classify_sea_animal(image_url)
    # print(result)
    mcp.run()
