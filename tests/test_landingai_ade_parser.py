from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from realdoc_bench.evaluate.parsers.landingai_ade import LandingAIADEParser


class _Job:
    def __init__(self, status: str, raw: dict[str, Any] | None = None, error: Any = None) -> None:
        self.status = status
        self.raw = raw or {}
        self.error = error
        self.job_id = "parse-test"


class _ParseJobs:
    def __init__(self, sequence: list[_Job]) -> None:
        self.sequence = sequence
        self.create_kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> _Job:
        self.create_kwargs = kwargs
        return _Job("pending")

    def get(self, job_id: str, **kwargs: Any) -> _Job:
        return self.sequence.pop(0)


class _Client:
    def __init__(self, sequence: list[_Job]) -> None:
        self.v2 = type("V2", (), {})()
        self.v2.parse_jobs = _ParseJobs(sequence)


def _payload() -> dict[str, Any]:
    return {
        "result": {
            "markdown": "**Invoice**\n\n- [x] Paid\n\n<table><tr><td>Total</td><td>10.00</td></tr></table>",
            "metadata": {"page_count": 2, "model_version": "dpt-3-pro-20261111", "failed_pages": [],
                         "billing": {"service_tier": "standard", "total_credits": 3.0}},
        }
    }


def test_landingai_ade_parser_returns_job_markdown(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("realdoc_bench.evaluate.parsers.landingai_ade._POLL_INTERVAL_S", 0)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    parser = LandingAIADEParser()
    parser._client = _Client([_Job("processing"), _Job("completed", _payload())])

    result = parser.parse(pdf)

    assert result.markdown.startswith("**Invoice**")
    assert "<table>" in result.markdown
    assert result.page_count == 2
    assert result.pages_processed == 2
    assert result.cost_estimate_usd == pytest.approx(0.03)
    assert result.raw == {"model_version": "dpt-3-pro-20261111", "credits": 3.0, "page_count": 2, "failed_pages": []}
    kwargs = parser._client.v2.parse_jobs.create_kwargs
    assert kwargs["model"] == "dpt-3-pro-20261111"
    assert kwargs["service_tier"] == "standard"
    assert kwargs["document"] == pdf


def test_landingai_ade_parser_raises_on_failed_job(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("realdoc_bench.evaluate.parsers.landingai_ade._POLL_INTERVAL_S", 0)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    error = type("E", (), {"code": "bad_document", "message": "unreadable"})()
    parser = LandingAIADEParser()
    parser._client = _Client([_Job("failed", error=error)])

    with pytest.raises(RuntimeError, match="bad_document"):
        parser.parse(pdf)


def test_landingai_ade_parser_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("ADE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ADE_API_KEY"):
        LandingAIADEParser()._ensure_client()
