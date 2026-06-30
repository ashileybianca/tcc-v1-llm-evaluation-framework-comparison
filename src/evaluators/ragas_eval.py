"""RAGAS-based evaluator backed by local Ollama and HuggingFace models."""

import time

import pandas as pd
from datasets import Dataset
from langchain_ollama import ChatOllama
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    LLMContextPrecisionWithReference,
    ContextRecall,
)
from tqdm import tqdm

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from evaluators.base_evaluator import BaseEvaluator
from ollama_utils import get_ollama_config


class RagasEvaluator(BaseEvaluator):
    """Evaluator that uses the RAGAS framework with a local Ollama judge and HuggingFace embeddings.

    Attributes:
        llm: LangChain-wrapped Ollama model used as the judge LLM.
        embeddings: LangChain-wrapped HuggingFace embeddings model.
        metrics: List of RAGAS metric instances to compute.
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        output_path: str,
        config: dict,
    ):
        """
        Args:
            dataset: DataFrame with columns question, ground_truth, context, answer.
            output_path: Directory where the checkpoint CSV is saved.
            config: Full application config dict.
        """
        super().__init__(dataset, output_path)

        runtime = get_ollama_config(config)

        self.llm = LangchainLLMWrapper(
            ChatOllama(
                model=config["evaluators"]["judge_model"],
                base_url=runtime["host"],
                keep_alive=runtime["evaluation_keep_alive"],
            )
        )

        self.embeddings = LangchainEmbeddingsWrapper(
            HuggingFaceEmbeddings(
                model_name=config["evaluators"].get(
                    "embeddings_model",
                    "sentence-transformers/all-MiniLM-L6-v2",
                ),
                model_kwargs={
                    "device": config["evaluators"].get(
                        "embeddings_device",
                        "cpu",
                    )
                },
                encode_kwargs={
                    "normalize_embeddings": True,
                },
            )
        )

        self.metrics = [
            AnswerRelevancy(
                llm=self.llm,
                embeddings=self.embeddings,
            ),
            LLMContextPrecisionWithReference(llm=self.llm),
            ContextRecall(llm=self.llm),
        ]

    def evaluate(self) -> pd.DataFrame:
        """Run RAGAS metrics on all pending rows and return the full results DataFrame.

        Returns:
            DataFrame with all evaluated rows, including scores for each metric.
        """
        start = self.resume_checkpoint()
        pending = self.dataset.iloc[start:]

        for _, row in tqdm(
            pending.iterrows(),
            total=len(pending),
            desc="Ragas",
        ):
            self.append_result(
                self._evaluate_row(row)
            )

        return pd.read_csv(self.checkpoint_path)

    def _evaluate_row(
        self,
        row: pd.Series,
    ) -> dict:
        """Evaluate a single row with all three RAGAS metrics and return a result dict.

        Args:
            row: A single dataset row with question, ground_truth, context, answer.

        Returns:
            Result dict as returned by build_result.
        """
        dataset = Dataset.from_dict(
            {
                "user_input": [row["question"]],
                "response": [row["answer"]],
                "retrieved_contexts": [[row["context"]]],
                "reference": [row["ground_truth"]],
            }
        )

        started = time.perf_counter()

        result = (
            evaluate(
                dataset=dataset,
                metrics=self.metrics,
            )
            .to_pandas()
            .fillna(-1)
        )

        elapsed = time.perf_counter() - started

        return self.build_result(
            question=row["question"],
            ground_truth=row["ground_truth"],
            context=row["context"],
            answer=row["answer"],
            answer_relevancy=result["answer_relevancy"].iloc[0],
            context_precision=result["llm_context_precision_with_reference"].iloc[0],
            context_recall=result["context_recall"].iloc[0],
            evaluation_time_seconds=round(elapsed, 4),
        )