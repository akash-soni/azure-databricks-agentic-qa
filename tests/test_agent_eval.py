from contextlib import nullcontext
from unittest.mock import MagicMock

import mlflow
import pytest

from policypilot.agent.tools import retrieve
from policypilot.eval.agent_eval import _TracedVectorStore
from policypilot.retrieval.base import SearchResult, VectorStore


@pytest.mark.parametrize("ticker", ["AAPL", None])
def test_traced_store_forwards_retrieval_filter(monkeypatch, ticker):
    span = MagicMock()
    monkeypatch.setattr(mlflow.tracing.fluent, "start_span", lambda **kwargs: nullcontext(span))
    monkeypatch.setattr(mlflow, "get_current_active_span", lambda: span)
    inner = MagicMock(spec=VectorStore)
    result = SearchResult(text="Filing text", score=0.9, metadata={"ticker": "AAPL"})
    inner.search.return_value = [result]

    results = retrieve(_TracedVectorStore(inner), "risk", k=2, ticker=ticker)

    assert results == [result]
    inner.search.assert_called_once_with("risk", k=2, ticker=ticker)
