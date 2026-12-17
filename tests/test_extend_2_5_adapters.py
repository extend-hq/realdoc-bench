from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from realdoc_bench.evaluate import parsers as _parsers  # noqa: F401
from realdoc_bench.evaluate.parsers.base import registry as parser_registry
from realdoc_bench.layout import processors as _processors  # noqa: F401
from realdoc_bench.layout.processors.base import registry as processor_registry
from realdoc_bench.shared.pricing.meter import credit_cost, parse_cost

PARSERS = [
    ("extend_performance_v2_5_0", "extend_performance_v2_0_0", "parse_performance", "2.5.0", "2.0.0"),
    ("extend_light_v1_5_0", "extend_light_v1_0_0", "parse_light", "1.5.0", "1.0.0"),
    ("extend_auto_v1_5_0", "extend_auto_v1_0_0", "parse_auto", "1.5.0", "1.0.0"),
]


def _assert_only_version_differs(
    registry: Any, new: str, old: str, engine: str, new_version: str, old_version: str
) -> None:
    new_cls, old_cls = registry.get(new), registry.get(old)
    assert (new_cls.name, new_cls.version) == (new, new_version)
    assert (old_cls.name, old_cls.version) == (old, old_version)
    assert (new_cls.engine, new_cls.engine_version) == (engine, new_version)
    assert (old_cls.engine, old_cls.engine_version) == (engine, old_version)
    assert new_cls.target == old_cls.target
    assert new_cls.config_extra == old_cls.config_extra
    assert new_cls().config_hash() != old_cls().config_hash()


@pytest.mark.parametrize(("new", "old", "engine", "new_version", "old_version"), PARSERS)
def test_parser_changes_only_the_version(
    new: str, old: str, engine: str, new_version: str, old_version: str
) -> None:
    _assert_only_version_differs(parser_registry, new, old, engine, new_version, old_version)


def test_layout_processor_changes_only_the_version() -> None:
    _assert_only_version_differs(
        processor_registry, "extend_v2_5_0", "extend_v2_0_0", "parse_performance", "2.5.0", "2.0.0"
    )


@pytest.mark.parametrize(
    ("name", "expected_cost"),
    [
        ("extend_performance_v2_5_0", 0.020),
        ("extend_light_v1_5_0", 0.004),
        ("extend_auto_v1_5_0", 0.012),
    ],
)
def test_parse_sends_pinned_config_and_meters_cost(
    name: str, expected_cost: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict[str, Any] = {}

    def create_and_poll(*, file: dict[str, Any], config: dict[str, Any]) -> Any:
        sent.update(config)
        return SimpleNamespace(
            output=SimpleNamespace(chunks=[SimpleNamespace(content="# Page 1")]),
            metrics=SimpleNamespace(page_count=2),
            usage=SimpleNamespace(credits=1.2),
        )

    class FakeExtend:
        def __init__(self, *, token: str, base_url: str) -> None:
            self.files = SimpleNamespace(upload=lambda file: SimpleNamespace(id="file_123"))
            self.parse_runs = SimpleNamespace(create_and_poll=create_and_poll)

    monkeypatch.setenv("EXTEND_API_KEY", "test-key")
    monkeypatch.setattr("extend_ai.Extend", FakeExtend)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    cls = parser_registry.get(name)
    result = cls().parse(pdf)

    assert sent == {
        "engine": cls.engine,
        "engineVersion": cls.engine_version,
        "target": "markdown",
        **cls.config_extra,
    }
    assert result.cost_estimate_usd == pytest.approx(expected_cost)


def test_documented_rates() -> None:
    assert parse_cost("extend_performance_v2_5_0", pages=1) == pytest.approx(0.010)
    assert parse_cost("extend_v2_5_0", pages=1) == pytest.approx(0.010)
    assert parse_cost("extend_light_v1_5_0", pages=1) == pytest.approx(0.002)
    assert credit_cost("extend_auto_v1_5_0", credits=1) == pytest.approx(0.010)
