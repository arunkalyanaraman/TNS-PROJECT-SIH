"""Step 6b - Generate an answer with a local Ollama model."""
import ollama

from . import config


def is_available(model: str = config.LLM_MODEL) -> tuple[bool, str]:
    """Check that the Ollama server is up and the model is pulled."""
    try:
        models = [m.model for m in ollama.list().models]
    except Exception:
        return False, "Ollama server is not running. Start it with `ollama serve`."
    if not any(m == model or m.startswith(model) for m in models):
        return False, f"Model '{model}' not found. Run `ollama pull {model}`."
    return True, "ok"


def generate(
    prompt: str,
    system: str,
    model: str = config.LLM_MODEL,
    temperature: float = config.TEMPERATURE,
) -> str:
    resp = ollama.chat(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        options={"temperature": temperature},
    )
    return resp.message.content.strip()
