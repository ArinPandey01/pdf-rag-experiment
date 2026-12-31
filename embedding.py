import json
import requests


def generate_embeddings(chunks, output_path=None):

    url = "http://localhost:11434/api/embed"
    model = "all-minilm"

    # Ask Ollama to reject chunks that exceed the model's token limit.
    payload = {
        "model": model,
        "input": chunks,
        "truncate": False,
    }

    try:
        response = requests.post(url, json=payload, timeout=(5, 120))
    except requests.Timeout as exc:
        raise TimeoutError("Ollama timed out while generating embeddings.") from exc
    except requests.ConnectionError as exc:
        raise ConnectionError("Cannot reach Ollama at localhost:11434. Check that it is running.") from exc
    except requests.RequestException as exc:
        raise RuntimeError("The Ollama embedding request failed.") from exc

    try:
        data = response.json()
    except ValueError as exc:
        raise ValueError(f"Ollama returned invalid JSON (HTTP {response.status_code}).") from exc

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from Ollama.")

    if not response.ok:
        message = str(data.get("error", response.reason))
        error_text = message.lower()
        if "context length" in error_text or "context window" in error_text:
            raise ValueError("A chunk exceeds the model's token limit. Use smaller chunks.")
        raise RuntimeError(f"Ollama returned HTTP {response.status_code}: {message}")

    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list):
        raise ValueError("Expected a list of embeddings from Ollama.")
    if len(embeddings) != len(chunks):
        raise ValueError("Ollama did not return one embedding per chunk.")

    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(embeddings, f, indent=2)

    return embeddings
