# Sea Animal Classifier — MCP Server

An MCP (Model Context Protocol) server that classifies sea animals from an image URL using a watsonx.ai deployed model.

Exposes one tool: `classify_sea_animal(image_url)`

---

## Requirements

- Python 3.9+
- pip

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in this directory with the following variables:

```env
IBM_API_KEY=your_ibm_cloud_api_key
WATSONX_URL=https://au-syd.ml.cloud.ibm.com
MODEL_URL=https://au-syd.ml.cloud.ibm.com/ml/v4/deployments/<deployment-id>/predictions?version=2021-05-01
```

| Variable | Description |
|---|---|
| `IBM_API_KEY` | IBM Cloud IAM API key used to obtain a bearer token |
| `WATSONX_URL` | Base URL for the watsonx.ai region |
| `MODEL_URL` | Full prediction endpoint URL from your watsonx.ai deployment |

> The server uses `python-dotenv` to load `.env` automatically on startup.

---

## Running Locally

```bash
python mcp_server.py
```

---

## Testing

Use the MCP Inspector to test the server interactively in a browser UI:

```bash
npx @modelcontextprotocol/inspector python mcp_server.py
```

Or call the tool directly from a Python script:

```python
import sys
sys.path.insert(0, "./mcp")
from mcp_server import classify_sea_animal

result = classify_sea_animal("https://upload.wikimedia.org/wikipedia/commons/4/41/Octopus3.jpg")
print(result)
```

---

## Deploying to watsonx Orchestrate

### 1. Set up a connection for credentials

```bash
orchestrate connections add -a sea-animal-classifier
for env in draft live; do
    orchestrate connections configure -a sea-animal-classifier --env $env --type team --kind key_value
    orchestrate connections set-credentials -a sea-animal-classifier --env $env \
        -e "IBM_API_KEY=$IBM_API_KEY" \
        -e "MODEL_URL=$MODEL_URL"
done
```

### 2. Push the MCP server

```bash
orchestrate toolkits add \
    --kind mcp \
    --name sea-animal-classifier \
    --description "Classifies sea animals from an image URL using a watsonx.ai model" \
    --package-root ./mcp \
    --command "python mcp_server.py" \
    --tools "*" \
    --app-id sea-animal-classifier
```

> Make sure you are logged in first: `orchestrate env activate <your-env>`

---

## Tool Reference

### `classify_sea_animal(image_url: str) -> dict`

Identifies the sea animal shown in an image.

**Arguments**

| Parameter | Type | Description |
|---|---|---|
| `image_url` | `str` | Publicly accessible URL to a JPEG or PNG image |

**Returns**

```json
{
  "predicted_class": "Octopus",
  "confidence": 0.9832,
  "top5": [
    { "class": "Octopus", "confidence": 0.9832 },
    { "class": "Squid", "confidence": 0.0091 },
    { "class": "Eel", "confidence": 0.0034 },
    { "class": "Fish", "confidence": 0.0021 },
    { "class": "Crabs", "confidence": 0.0011 }
  ]
}
```

**Supported classes:** Clams, Corals, Crabs, Dolphin, Eel, Fish, Jelly Fish, Lobster, Nudibranchs, Octopus, Penguin, Puffers, Rays, Sea Otter, Sea Urchins, Seahorse, Seal, Shrimp, Squid, Starfish, Turtle Tortoise, Whale
