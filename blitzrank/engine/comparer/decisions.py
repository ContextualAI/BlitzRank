import json
import time
from abc import abstractmethod
from dataclasses import dataclass
from itertools import combinations
from typing import Generic, TypeVar, cast

import litellm
from litellm.types.decisions import (
    MAX_DECISION_QUESTIONS,
    OpenAIChoiceAnswer,
    OpenAIDecisionAnswer,
    OpenAIDecisionResponse,
    OpenAIPredicateAnswer,
)

from .base import BaseComparer
from .client import API_TIMEOUT
from .listwise_rank_gpt import ListwiseRankGptResult
from ..utils.retry_utils import async_retry


@dataclass
class DecisionsResult(ListwiseRankGptResult):
    """Listwise ranking by pairwise wins, with input order breaking ties."""

    edges: list[tuple[int, int]]
    num_requests: int


@dataclass
class DecisionsPairwiseChoiceResult(DecisionsResult):
    pass


@dataclass
class DecisionsPairwiseBooleanResult(DecisionsResult):
    pass


ResultT = TypeVar("ResultT", bound=DecisionsResult)


@async_retry()
async def _request(payload: dict) -> OpenAIDecisionResponse:
    # The SDK returns the OpenAI-compatible response for a list of questions.
    return cast(OpenAIDecisionResponse, await litellm.adecisions(**payload))


class DecisionsComparer(BaseComparer, Generic[ResultT]):
    result_type: type[ResultT]

    def __init__(
        self, model: str, max_doc_tokens: int, max_query_tokens: int = 1024,
        decisions_question_cap: int = MAX_DECISION_QUESTIONS,
    ):
        super().__init__(model, max_doc_tokens, max_query_tokens)
        if type(decisions_question_cap) is not int or not 1 <= decisions_question_cap <= MAX_DECISION_QUESTIONS:
            raise ValueError(f"decisions_question_cap must be an integer from 1 to {MAX_DECISION_QUESTIONS}")
        self.decisions_question_cap = decisions_question_cap

    def _normalize_model(self, model: str) -> str:
        return model

    @abstractmethod
    def _make_question(self, name: str, left: str, right: str) -> dict:
        pass

    @abstractmethod
    def _left_wins(self, name: str, answer: OpenAIDecisionAnswer) -> bool:
        pass

    async def compare(self, query: str, docs: list[str]) -> ResultT:
        pairs = list(combinations(range(len(docs)), 2))
        labels = [f"Doc {i}" for i in range(1, len(docs) + 1)]
        shared_input = ""
        num_trimmed_docs = 0
        if pairs:
            sections = [f"Query: {self._prepare_query(query)}"]
            for label, doc in zip(labels, docs):
                text, trimmed = self._prepare_doc_with_trim_status(doc)
                sections.append(f"{label}: {text}")
                num_trimmed_docs += trimmed
            shared_input = "\n\n".join(sections)

        prompts, responses, edges = [], [], []
        wins = [0] * len(docs)
        input_tokens = output_tokens = thought_tokens = 0
        latency_ms = 0.0
        cap = self.decisions_question_cap
        for start in range(0, len(pairs), cap):
            named_pairs = {f"pair_{i + 1}_{j + 1}": (i, j) for i, j in pairs[start:start + cap]}
            payload = dict(
                model=self.model,
                input=shared_input,
                questions=[self._make_question(name, labels[i], labels[j]) for name, (i, j) in named_pairs.items()],
                timeout=API_TIMEOUT,
            )
            started = time.perf_counter()
            response = await _request(payload)
            latency_ms += (time.perf_counter() - started) * 1000

            answers: dict[str, OpenAIDecisionAnswer] = {}
            for answer in response.answers:
                name = answer.name
                if name is None or name not in named_pairs:
                    continue
                if name in answers:
                    raise ValueError(f"{name}: duplicate Decisions answer")
                answers[name] = answer
            for name, (i, j) in named_pairs.items():
                answer = answers.get(name)
                if answer is None:
                    raise ValueError(f"{name}: missing Decisions answer")
                if answer.type == "refusal":
                    raise ValueError(f"{name}: Decisions request refused")
                winner, loser = (i, j) if self._left_wins(name, answer) else (j, i)
                edges.append((winner, loser))
                wins[winner] += 1

            usage = getattr(response, "usage", None)
            input_tokens += getattr(usage, "input_tokens", 0) or 0
            output_tokens += getattr(usage, "output_tokens", 0) or 0
            thought_tokens += getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0
            prompts.append(payload)
            responses.append(response.model_dump(mode="json"))

        return self.result_type(
            permutation=sorted(range(len(docs)), key=lambda i: -wins[i]),
            missing_indices=[],
            duplicate_indices=[],
            num_trimmed_docs=num_trimmed_docs,
            edges=edges,
            num_requests=len(prompts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=thought_tokens,
            latency_ms=latency_ms,
            model=self.model,
            raw_prompt=prompts,
            raw_response=json.dumps(responses),
        )


class DecisionsPairwiseChoice(DecisionsComparer[DecisionsPairwiseChoiceResult]):
    result_type = DecisionsPairwiseChoiceResult

    def _make_question(self, name: str, left: str, right: str) -> dict:
        return {
            "type": "choice",
            "name": name,
            "instructions": f"Between {left} and {right}, which is more relevant to the query?",
            "choices": [
                {"value": "left", "description": left},
                {"value": "right", "description": right},
            ],
        }

    def _left_wins(self, name: str, answer: OpenAIDecisionAnswer) -> bool:
        if not isinstance(answer, OpenAIChoiceAnswer):
            raise ValueError(f"{name}: expected a choice answer")
        choice = getattr(answer, "choice", None)
        if choice not in ("left", "right"):
            raise ValueError(f"{name}: invalid choice {choice!r}")
        return choice == "left"


class DecisionsPairwiseBoolean(DecisionsComparer[DecisionsPairwiseBooleanResult]):
    result_type = DecisionsPairwiseBooleanResult

    def _make_question(self, name: str, left: str, right: str) -> dict:
        return {
            "type": "predicate",
            "name": name,
            "instructions": f"Is {left} more relevant to the query than {right}?",
        }

    def _left_wins(self, name: str, answer: OpenAIDecisionAnswer) -> bool:
        if not isinstance(answer, OpenAIPredicateAnswer):
            raise ValueError(f"{name}: expected a predicate answer")
        probability = getattr(answer, "probability", None)
        if type(probability) not in (float, int) or not 0 <= probability <= 1:
            raise ValueError(f"{name}: invalid probability {probability!r}")
        return probability >= 0.5
