"""Dataset preprocessing and response generation utilities."""

import re
from pathlib import Path

import pandas as pd

from ollama_utils import build_ollama_client, get_ollama_config


def _parse_ground_truth(answers_str: str) -> str:
    """Extract the first answer text from the serialised SQuAD answers column.

    Args:
        answers_str: Raw value from the SQuAD 'answers' column.

    Returns:
        The first answer string, or the raw input if parsing fails.
    """
    text = str(answers_str)
    array_match = re.search(r"array\(\[(.*?)\],\s*dtype=object\)", text, flags=re.DOTALL)
    if array_match:
        first_item = re.search(r"['\"](.+?)['\"]", array_match.group(1), flags=re.DOTALL)
        if first_item:
            return first_item.group(1).strip()
    return text


def preprocess_dataset(config) -> pd.DataFrame:
    """Load and normalise the dataset, saving a snapshot to disk.

    Args:
        config: Full application config dict.

    Returns:
        DataFrame with columns: question, ground_truth, context, model_input.
    """
    ds_config = config["dataset"]
    df = pd.read_csv(ds_config["path"])

    if "limit" in ds_config:
        df = df.head(ds_config["limit"])

    processed = pd.DataFrame(
        {
            "question": df["question"].astype(str).str.strip(),
            "ground_truth": df["answers"].apply(_parse_ground_truth).astype(str).str.strip(),
            "context": df["context"].astype(str).str.strip(),
        }
    )

    processed["model_input"] = processed.apply(
        lambda row: (
            f"Context: {row['context']}\n\n"
            f"Question: {row['question']}\n\n"
        ),
        axis=1,
    )

    output_dir = Path(config["output_path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_path = output_dir / "preprocessed_dataset.csv"
    processed.to_csv(preprocessed_path, index=False)
    print(f"saved -> {preprocessed_path}")

    return processed


def generate(config, client=None):
    """Run the generation model on each preprocessed row and return a DataFrame with answers.

    Args:
        config: Full application config dict.
        client: Optional pre-built Ollama client. A new one is created if not provided.

    Returns:
        DataFrame with columns: question, ground_truth, context, answer.
    """
    model_name = config["ollama_model"]
    runtime = get_ollama_config(config)
    keep_alive = runtime["generation_keep_alive"]
    client = client or build_ollama_client(config)
    processed = preprocess_dataset(config)

    answers = []
    for idx, row in processed.iterrows():
        response = client.generate(
            model=model_name,
            prompt=row["model_input"],
            stream=False,
            keep_alive=keep_alive,
        )
        answers.append(response["response"].strip())

        if (idx + 1) % 10 == 0:
            print(f"Processed {idx + 1}/{len(processed)}")

    return pd.DataFrame(
        {
            "question": processed["question"].tolist(),
            "ground_truth": processed["ground_truth"].tolist(),
            "context": processed["context"].tolist(),
            "answer": answers,
        }
    )
