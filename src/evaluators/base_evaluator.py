"""Shared evaluator base class and checkpoint helpers."""

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class BaseEvaluator(ABC):
    """Abstract base class shared by all evaluators.

    Attributes:
        dataset: The dataset of question/answer/context rows to evaluate.
        output_path: Directory where checkpoint CSV files are saved.
    """

    def __init__(
        self,
        dataset: pd.DataFrame,
        output_path: str,
    ):
        """
        Args:
            dataset: DataFrame with columns question, ground_truth, context, answer.
            output_path: Path to the directory where results will be saved.
        """
        self.dataset = dataset
        self.output_path = Path(output_path)

    @property
    def checkpoint_path(self) -> Path:
        """Path to the CSV checkpoint file for this evaluator.

        Returns:
            Path pointing to <output_path>/<ClassName>.csv.
        """
        return self.output_path / f"{self.__class__.__name__}.csv"

    def resume_checkpoint(self) -> int:
        """Return the number of already-evaluated rows, or 0 if no checkpoint exists.

        Returns:
            Number of rows already saved in the checkpoint file.
        """
        if not self.checkpoint_path.exists():
            return 0

        return len(pd.read_csv(self.checkpoint_path))

    def append_result(self, result: dict) -> None:
        """Append a single result row to the checkpoint CSV.

        Args:
            result: Dict mapping column names to values, as returned by build_result.
        """
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([result]).to_csv(self.checkpoint_path, mode="a", header=not self.checkpoint_path.exists(), index=False)

    def build_result(
        self,
        *,
        question: str,
        ground_truth: str,
        context: str,
        answer: str,
        answer_relevancy: float,
        context_precision: float,
        context_recall: float,
        evaluation_time_seconds: float,
    ) -> dict:
        """Build the standardised result dict saved to the checkpoint CSV.

        Args:
            question: The input question.
            ground_truth: The expected correct answer.
            context: The retrieved context used to generate the answer.
            answer: The model's generated answer.
            answer_relevancy: Score for how relevant the answer is to the question.
            context_precision: Score for how precise the context is.
            context_recall: Score for how well the context covers the ground truth.
            evaluation_time_seconds: Wall-clock time taken to evaluate this row.

        Returns:
            Dict with all fields ready to be appended to the checkpoint CSV.
        """
        return {
            "question": question,
            "ground_truth": ground_truth,
            "context": context,
            "answer": answer,
            "answer_relevancy": answer_relevancy,
            "context_precision": context_precision,
            "context_recall": context_recall,
            "evaluation_time_seconds": evaluation_time_seconds,
        }

    @abstractmethod
    def evaluate(self) -> pd.DataFrame:
        """Run the evaluation and return the complete results DataFrame."""
        ...