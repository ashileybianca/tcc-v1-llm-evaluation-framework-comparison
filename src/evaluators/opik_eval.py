"""Opik-based evaluator backed by Ollama's OpenAI-compatible endpoint."""

import os
import time

import pandas as pd
from opik.evaluation.metrics import (
    AnswerRelevance,
    ContextPrecision,
    ContextRecall,
)
from tqdm import tqdm

from evaluators.base_evaluator import BaseEvaluator


class OpikEvaluator(BaseEvaluator):
    """Evaluator that uses the Opik framework via Ollama's OpenAI-compatible API.

    Attributes:
        answer_relevance: Opik metric for answer relevancy.
        context_precision: Opik metric for context precision.
        context_recall: Opik metric for context recall.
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

        os.environ.setdefault("OPENAI_API_KEY", "ollama")
        os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:11434/v1")

        model = f"openai/{config['evaluators']['judge_model']}"

        self.answer_relevance = AnswerRelevance(model=model)
        self.context_precision = ContextPrecision(model=model)
        self.context_recall = ContextRecall(model=model)

    def evaluate(self) -> pd.DataFrame:
        """Run Opik metrics on all pending rows and return the full results DataFrame.

        Returns:
            DataFrame with all evaluated rows, including scores for each metric.
        """
        start = self.resume_checkpoint()
        pending = self.dataset.iloc[start:]

        for _, row in tqdm(
            pending.iterrows(),
            total=len(pending),
            desc="Opik",
        ):
            self.append_result(self._evaluate_row(row))

        return pd.read_csv(self.checkpoint_path)

    def _evaluate_row(self, row: pd.Series) -> dict:
        """Score a single row with all three Opik metrics and return a result dict.

        Args:
            row: A single dataset row with question, ground_truth, context, answer.

        Returns:
            Result dict as returned by build_result.
        """
        started = time.perf_counter()

        answer_relevancy = self.answer_relevance.score(
            input=row["question"],
            output=row["answer"],
            context=[row["context"]],
        ).value

        context_precision = self.context_precision.score(
            input=row["question"],
            output=row["answer"],
            expected_output=row["ground_truth"],
            context=[row["context"]],
        ).value

        context_recall = self.context_recall.score(
            input=row["question"],
            output=row["answer"],
            expected_output=row["ground_truth"],
            context=[row["context"]],
        ).value

        elapsed = time.perf_counter() - started

        return self.build_result(
            question=row["question"],
            ground_truth=row["ground_truth"],
            context=row["context"],
            answer=row["answer"],
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            context_recall=context_recall,
            evaluation_time_seconds=round(elapsed, 4),
        )