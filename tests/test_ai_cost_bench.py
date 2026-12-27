"""Unit and live-dataset tests for ai-compute-cost-bench."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from ai_compute_cost_bench.cli import main as cli_main
from ai_compute_cost_bench.engine import (
    calculate_breakeven,
    evaluate_gpu_workload,
    load_ai_plans,
    load_cloud_gpus,
)


def test_datasets_have_59_verified_entries() -> None:
    plans_doc = load_ai_plans(live_refresh=False)
    gpus_doc = load_cloud_gpus()
    assert len(plans_doc["plans"]) == 41
    assert len(gpus_doc["gpus"]) == 18
    assert len(plans_doc["plans"]) + len(gpus_doc["gpus"]) >= 55


def test_gpu_80gb_160h_math_and_ordering() -> None:
    report = evaluate_gpu_workload(min_vram_gb=80, hours=160)
    assert report["matched_count"] >= 10
    costs = [r["total_cost_usd"] for r in report["results"]]
    assert costs == sorted(costs)
    for row in report["results"]:
        assert row["vram_gb"] >= 80
        assert row["total_cost_usd"] > 0
        if row["vram_gb"] == 141:
            assert row["fits_single_gpu"] is True
            assert row["max_concurrent_32k_seqs"] >= 1


def test_breakeven_120_daily_prompts_18k_tokens() -> None:
    report = calculate_breakeven(
        daily_prompts=120,
        avg_input_tokens=18000,
        avg_output_tokens=1400,
        cache_hit_ratio=0.50,
        workdays_per_month=22,
        api_model="claude-sonnet-4-5",
    )
    assert report["workload"]["monthly_prompts"] == 2640
    assert report["workload"]["monthly_input_tokens_m"] == 47.52
    assert report["api_estimates"]["uncached_monthly_usd"] > report["api_estimates"]["cached_monthly_usd"]
    assert report["api_estimates"]["cached_monthly_usd"] > 100.0
    # At 47.52M input tokens & 120 prompts/day, Claude Max 5x ($100) fits and beats raw API cost
    assert "Claude Max 5x" in report["recommendation"]["optimal_strategy"]


def test_cli_gpu_and_breakeven_commands(capsys) -> None:
    rc1 = cli_main(["gpu", "--vram", "80", "--hours", "160", "--json"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["query"]["min_vram_gb"] == 80
    assert out1["matched_count"] >= 10

    rc2 = cli_main(["breakeven", "--daily-prompts", "120", "--avg-input-tokens", "18000", "--json"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["workload"]["daily_prompts"] == 120
    assert out2["workload"]["avg_input_tokens"] == 18000


def test_live_github_raw_dataset_fetch() -> None:
    doc = load_ai_plans(live_refresh=True, timeout=10.0)
    assert doc["_loaded_from"] == "live_github_raw"
    assert len(doc["plans"]) >= 41
