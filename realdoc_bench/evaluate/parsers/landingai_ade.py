"""LandingAI ADE parse adapter: DPT-3 Parse Jobs (v2 API), PDF in, markdown out.

Uploads the PDF as a v2 parse job, polls until it completes and returns the
job's markdown unchanged. DPT-3 markdown is already the scorer's input
format: headings and key/value lines as markdown, checkboxes as ``- [ ]`` /
``- [x]``, tables as HTML. No grounding anchors or chunk ids are embedded, so
nothing is stripped.

Parse jobs have no page limit (the synchronous endpoint stops at 100 pages)
and the model snapshot is pinned, so a run is reproducible against a named
model rather than whatever ``latest`` points at.

Auth: ``ADE_API_KEY``, passed to the SDK explicitly.
Pricing: ADE bills credits; the job reports ``metadata.billing.total_credits``
and ``landingai_ade*`` in catalog.yaml converts credits to dollars at list
price. Page count comes from ``metadata.page_count``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from realdoc_bench.evaluate.parsers.base import (
    ParseProvider,
    ParseResult,
    register_parser,
)
from realdoc_bench.shared.io.cache import sha256_text
from realdoc_bench.shared.pricing.meter import credit_cost

_POLL_INTERVAL_S = 3.0
_JOB_TIMEOUT_S = 60 * 60
_REQUEST_TIMEOUT_S = 300.0


def _credits(metadata: Mapping[str, Any]) -> float | None:
    billing = metadata.get("billing")
    if isinstance(billing, Mapping):
        credits = billing.get("total_credits")
        if isinstance(credits, (int, float)) and not isinstance(credits, bool):
            return float(credits)
    return None


@register_parser("landingai_ade", version="dpt-3-pro-20261111")
class LandingAIADEParser(ParseProvider):
    """LandingAI ADE v2 Parse Jobs on DPT-3 Pro, standard service tier."""

    model: str = "dpt-3-pro-20261111"
    service_tier: str = "standard"

    def __init__(self) -> None:
        self._client: Any | None = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            from landingai_ade import LandingAIADE

            api_key = os.environ.get("ADE_API_KEY")
            if not api_key:
                raise RuntimeError("ADE_API_KEY not set")
            self._client = LandingAIADE(apikey=api_key)
        return self._client

    def config_hash(self) -> str:
        return sha256_text(f"{self.name}|{self.version}|model={self.model}|tier={self.service_tier}|sig=1")[:7]

    def _wait(self, client: Any, job_id: str) -> Mapping[str, Any]:
        deadline = time.monotonic() + _JOB_TIMEOUT_S
        while True:
            job = client.v2.parse_jobs.get(job_id, timeout=60.0)
            status = getattr(getattr(job, "status", None), "value", getattr(job, "status", None))
            if status == "completed":
                raw = getattr(job, "raw", None) or {}
                payload = raw.get("result") if raw.get("result") is not None else raw.get("data")
                if not isinstance(payload, Mapping):
                    raise RuntimeError(f"parse job {job_id} completed without an inline result")
                return payload
            if status in ("failed", "cancelled"):
                error = getattr(job, "error", None)
                raise RuntimeError(
                    f"parse job {job_id} {status}: {getattr(error, 'code', '')} {getattr(error, 'message', '')}".strip()
                )
            if time.monotonic() > deadline:
                raise TimeoutError(f"parse job {job_id} still {status} after {_JOB_TIMEOUT_S}s")
            time.sleep(_POLL_INTERVAL_S)

    def parse(self, pdf_path: Path, *, cache_dir: Path | None = None) -> ParseResult:
        del cache_dir
        client = self._ensure_client()
        t0 = time.perf_counter()
        job = client.v2.parse_jobs.create(
            document=pdf_path,
            model=self.model,
            service_tier=self.service_tier,
            timeout=_REQUEST_TIMEOUT_S,
        )
        payload = self._wait(client, job.job_id)
        latency = time.perf_counter() - t0

        metadata = payload.get("metadata") or {}
        pages = metadata.get("page_count")
        pages = pages if isinstance(pages, int) and pages > 0 else None
        credits = _credits(metadata)
        return ParseResult(
            markdown=payload.get("markdown") or "",
            page_count=pages,
            latency_sec=latency,
            cost_estimate_usd=credit_cost(self.name, credits=credits),
            pages_processed=pages,
            raw={
                "model_version": metadata.get("model_version"),
                "credits": credits,
                "page_count": pages,
                "failed_pages": list(metadata.get("failed_pages") or []),
            },
            provider=self.name,
            version=self.version,
            config_hash=self.config_hash(),
        )
