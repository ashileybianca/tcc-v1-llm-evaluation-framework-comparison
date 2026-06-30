"""Shared helpers for configuring and using Ollama clients."""

from ollama import Client


def get_ollama_config(config: dict) -> dict:
    """Return Ollama runtime settings merged with defaults.

    Args:
        config: Full application config dict.

    Returns:
        Dict with keys: host, generation_keep_alive, evaluation_keep_alive,
        unload_generation_before_evaluation, unload_judge_after_evaluation.
    """
    defaults = {
        "host": "http://localhost:11434",
        "generation_keep_alive": 0,
        "evaluation_keep_alive": 0,
        "unload_generation_before_evaluation": True,
        "unload_judge_after_evaluation": True,
    }
    runtime = config.get("ollama", {})
    return {**defaults, **runtime}


def build_ollama_client(config: dict) -> Client:
    """Create an Ollama client from config.

    Args:
        config: Full application config dict.

    Returns:
        Configured Ollama Client instance.
    """
    runtime = get_ollama_config(config)
    return Client(host=runtime["host"])


def unload_model(client: Client, model_name: str) -> None:
    """Unload a model from Ollama memory.

    Args:
        client: Ollama client instance.
        model_name: Name of the model to unload.
    """
    client.generate(model=model_name, prompt="", keep_alive=0)
