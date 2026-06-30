"""DeepEval-based evaluator backed by a local Ollama judge."""

import json
import re
import time

import pandas as pd
from deepeval import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel

from evaluators.base_evaluator import BaseEvaluator
from ollama_utils import build_ollama_client, get_ollama_config


class OllamaJudge(DeepEvalBaseLLM):
    """DeepEval-compatible judge that routes evaluation calls to a local Ollama model.

    Attributes:
        model_name: Name of the Ollama model used as judge.
        client: Ollama client instance.
        keep_alive: Seconds to keep the model loaded after each request.
    """

    def __init__(self, model_name: str, client, keep_alive):
        """
        Args:
            model_name: Ollama model identifier (e.g. "llama3").
            client: Configured Ollama client.
            keep_alive: Seconds to keep the model loaded after a request.
        """
        self.model_name = model_name
        self.client = client
        self.keep_alive = keep_alive

    def load_model(self):
        """Return the model identifier expected by DeepEval."""
        return self.model_name

    def generate(self, prompt: str, schema: BaseModel = None):
        """Send a prompt to Ollama and return the response, optionally parsed into a schema.

        Args:
            prompt: The evaluation prompt to send.
            schema: Optional Pydantic model to parse the JSON response into.

        Returns:
            Parsed schema instance if schema is provided, otherwise the raw response string.
        """
        response_args = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": self.keep_alive,
        }

        if schema:
            response_args["format"] = schema.model_json_schema()

        response = self.client.generate(**response_args)
        text = response["response"].strip()

        if not schema:
            return text

        try:
            return schema(**json.loads(text))
        except Exception:
            pass

        # fallback: extract first JSON object from mixed text
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                return schema(**json.loads(match.group(0)))
            except Exception:
                pass

        raise ValueError("Evaluation LLM outputted an invalid JSON. Please use a better evaluation model.")

    async def a_generate(self, prompt: str, schema: BaseModel = None, **kwargs):
        """Async wrapper around `generate` for DeepEval compatibility."""
        return self.generate(prompt, schema)

    async def a_generate_raw_response(self, prompt: str, **kwargs):
        """Return the raw text response and a zero cost placeholder."""
        return self.generate(prompt), 0

    def get_model_name(self):
        """Expose the judge model name to DeepEval internals."""
        return self.model_name


class DeepEvalEvaluator(BaseEvaluator):
    """Evaluator that uses the DeepEval framework with a local Ollama judge.

    Attributes:
        judge: OllamaJudge instance used to score each test case.
    """

    def __init__(self, dataset: pd.DataFrame, output_path: str, config: dict):
        """
        Args:
            dataset: DataFrame with columns question, ground_truth, context, answer.
            output_path: Directory where the checkpoint CSV is saved.
            config: Full application config dict.
        """
        super().__init__(dataset, output_path)
        runtime = get_ollama_config(config)
        self.judge = OllamaJudge(
            model_name=config["evaluators"]["judge_model"],
            client=build_ollama_client(config),
            keep_alive=runtime["evaluation_keep_alive"],
        )

    def evaluate(self):
        """Run DeepEval metrics on all pending rows and return the full results DataFrame.

        Returns:
            DataFrame with all evaluated rows, including scores for each metric.
        """
        done = self.resume_checkpoint()
        pending = self.dataset.iloc[done:]

        metrics = [
            AnswerRelevancyMetric(model=self.judge, include_reason=False),
            ContextualPrecisionMetric(model=self.judge, include_reason=False),
            ContextualRecallMetric(model=self.judge, include_reason=False),
        ]
        for metric in metrics:
            if hasattr(metric, "async_mode"):
                metric.async_mode = False

        async_config = AsyncConfig(run_async=False, max_concurrent=1)
        display_config = DisplayConfig(show_indicator=False, print_results=False)

        for _, row in pending.iterrows():
            question = row["question"]
            ground_truth = row["ground_truth"]
            context = row["context"]
            answer = row["answer"]

            test_case = LLMTestCase(
                input=question,
                actual_output=answer,
                expected_output=ground_truth,
                retrieval_context=[context],
            )
            try:
                started = time.perf_counter()
                results = evaluate(
                    test_cases=[test_case],
                    metrics=metrics,
                    async_config=async_config,
                    display_config=display_config,
                )
                elapsed = time.perf_counter() - started
                result = results.test_results[0]

                scores = {m.name: m.score for m in result.metrics_data}
                self.append_result(
                    self.build_result(
                        question=result.input,
                        ground_truth=result.expected_output,
                        context=context,
                        answer=result.actual_output,
                        answer_relevancy=scores.get("Answer Relevancy", -1),
                        context_precision=scores.get("Contextual Precision", -1),
                        context_recall=scores.get("Contextual Recall", -1),
                        evaluation_time_seconds=round(elapsed, 4),
                    )
                )
            except Exception as exc:
                print(f"[DeepEvalEvaluator] row failed; writing -1 metrics. Error: {exc}")
                self.append_result(
                    self.build_result(
                        question=question,
                        ground_truth=ground_truth,
                        context=context,
                        answer=answer,
                        answer_relevancy=-1,
                        context_precision=-1,
                        context_recall=-1,
                        evaluation_time_seconds=-1,
                    )
                )

        return pd.read_csv(self.checkpoint_path)
