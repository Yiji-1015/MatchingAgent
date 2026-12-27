from __future__ import annotations

import operator
from typing import Annotated

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class RetrievalSource(TypedDict):
    query: str
    query_kind: str
    rank: int
    score: float | None


class CandidateHit(TypedDict):
    username: str
    message: str
    sources: list[RetrievalSource]


class FailureLog(TypedDict):
    detail: str
    failed_query: str
    failed_matched_message: str
    failed_matched_candidate: str
    certainty: int


class TraceEvent(TypedDict):
    node: str
    detail: str


def add_selector_opinions(left: list[str], right: list[str]) -> list[str]:
    """Append opinions from the parallel selectors; an empty list starts over."""
    return left + right if right else []


def append_unique_failures(
    left: list[FailureLog], right: list[FailureLog]
) -> list[FailureLog]:
    """Append failures without duplicating the same query/candidate pair."""
    merged = list(left)
    seen = {
        (item["failed_query"], item["failed_matched_candidate"])
        for item in merged
    }
    for item in right:
        key = (item["failed_query"], item["failed_matched_candidate"])
        if key not in seen:
            merged.append(item)
            seen.add(key)
    return merged


class AgentState(TypedDict, total=False):
    """Shared state for one matching run.

    Nodes return partial updates. Reducers are reserved for channels written by
    parallel selector nodes or accumulated across evaluator retry cycles.
    """

    # Fields from the thesis implementation
    input_message: str
    username: str
    count: Annotated[int, operator.add]  # nodes executed so far
    evaluation_count: int

    hypernym: str
    matching_target: str

    matched_message: str | None
    matched_username: str | None
    certainty: int | None
    fail_or_not: str

    messages: str
    last_agent: str
    next_agent: str

    analyzed_message: str | None
    search_info: str | None
    reformed_query: str | None
    candidates: list[str]

    selectors_history: Annotated[list[str], add_selector_opinions]
    failure_log: Annotated[list[FailureLog], append_unique_failures]
    history: Annotated[list[BaseMessage], add_messages]

    # Fields added for this version
    reformed_queries: list[str]
    candidate_hits: list[CandidateHit]
    retry_count: int
    trace: Annotated[list[TraceEvent], operator.add]


def get_initial_state(input_message: str, username: str = "Guest") -> AgentState:
    return {
        "input_message": input_message,
        "username": username,
        "count": 0,
        "evaluation_count": 0,
        "hypernym": "",
        "matching_target": "",
        "matched_message": None,
        "matched_username": None,
        "certainty": None,
        "fail_or_not": "",
        "messages": input_message,
        "last_agent": "User",
        "next_agent": "Orchestrator",
        "analyzed_message": None,
        "search_info": None,
        "reformed_query": None,
        "candidates": [],
        "selectors_history": [],
        "failure_log": [],
        "history": [HumanMessage(content=input_message)],
        "reformed_queries": [],
        "candidate_hits": [],
        "retry_count": 0,
        "trace": [{"node": "User", "detail": input_message}],
    }
