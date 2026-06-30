"""Run the end-to-end generation and evaluation pipeline."""

from pathlib import Path

import pandas as pd
import yaml

from evaluators.deepeval_eval import DeepEvalEvaluator
from evaluators.opik_eval import OpikEvaluator
from evaluators.ragas_eval import RagasEvaluator
from ollama_utils import (
    build_ollama_client,
    get_ollama_config,
    unload_model,
)
from generation.generator import generate, preprocess_dataset


def load_config() -> dict:
    """Load the YAML configuration file.

    Returns:
        Parsed config dict from config.yaml.
    """
    with open("config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_or_generate_dataset(
    config: dict,
) -> pd.DataFrame:
    """Return the generated responses dataset, using a cached file if available.

    Args:
        config: Full application config dict.

    Returns:
        DataFrame with columns: question, ground_truth, context, answer.
    """
    generated_path = Path(config["output_path"]) / "generated_responses.csv"

    preprocess_dataset(config)

    if generated_path.exists():
        return pd.read_csv(generated_path)[["question", "ground_truth", "context", "answer"]]

    client = build_ollama_client(config)
    dataset = generate(config, client=client)
    dataset.to_csv(generated_path, index=False)

    runtime = get_ollama_config(config)

    if runtime["unload_generation_before_evaluation"]:
        generation_model = config["ollama_model"]
        judge_model = config["evaluators"]["judge_model"]

        if generation_model != judge_model:
            unload_model(client, generation_model)

    return dataset


def build_evaluators(
    dataset: pd.DataFrame,
    config: dict,
):
    """Instantiate all evaluators with the given dataset and config.

    Args:
        dataset: DataFrame with columns question, ground_truth, context, answer.
        config: Full application config dict.

    Returns:
        List of BaseEvaluator instances.
    """
    return [
        DeepEvalEvaluator(
            dataset=dataset,
            output_path=config["output_path"],
            config=config,
        ),
        RagasEvaluator(
            dataset=dataset,
            output_path=config["output_path"],
            config=config,
        ),
        OpikEvaluator(
            dataset=dataset,
            output_path=config["output_path"],
            config=config,
        ),
    ]


def run_evaluators(
    dataset: pd.DataFrame,
    config: dict,
) -> None:
    """Run all evaluators sequentially and unload the judge model when done.

    Args:
        dataset: DataFrame with columns question, ground_truth, context, answer.
        config: Full application config dict.
    """
    for evaluator in build_evaluators(dataset, config):
        evaluator.evaluate()

    runtime = get_ollama_config(config)

    if runtime["unload_judge_after_evaluation"]:
        client = build_ollama_client(config)
        unload_model(client, config["evaluators"]["judge_model"])


def main():
    """Entry point: load config, generate responses, and run all evaluators."""
    config = load_config()
    dataset = load_or_generate_dataset(config)
    run_evaluators(dataset, config)


if __name__ == "__main__":
    main()