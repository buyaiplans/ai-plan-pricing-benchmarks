#!/usr/bin/env python3
"""Command-line interface for ai-compute-cost-bench (`ai-cost-bench`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .engine import (
    API_MODEL_RATES,
    PRECISION_BYTES,
    calculate_breakeven,
    evaluate_gpu_workload,
    load_ai_plans,
)


def _print_gpu_table(report: dict) -> None:
    q = report["query"]
    fp = report["workload_footprint"]
    print(
        f"=== Cloud GPU & Colab CCU Benchmark (min_vram={q['min_vram_gb']}GB, hours={q['hours']}h) ==="
    )
    print(
        f"Target Model Footprint: {fp['model_params_b']}B @ {fp['precision'].upper()} -> "
        f"{fp['weights_with_overhead_gb']} GB weights (+{fp['kv_gb_per_32k_seq']} GB per 32K KV seq)\n"
    )
    header = (
        f"{'Provider':<13} {'GPU Model':<23} {'VRAM':>6} {'$/hr':>7} "
        f"{'Total USD':>10} {'32K Seqs':>9}  {'Billing / Tier'}"
    )
    print(header)
    print("-" * len(header))
    for r in report["results"]:
        seqs = str(r["max_concurrent_32k_seqs"]) if r["fits_single_gpu"] else "TP>=2"
        print(
            f"{r['provider']:<13} {r['gpu_model']:<23} {str(r['vram_gb'])+'GB':>6} "
            f"${r['hourly_usd']:>6.2f} ${r['total_cost_usd']:>9.2f} {seqs:>9}  {r['billing_detail']}"
        )


def _print_breakeven_table(report: dict) -> None:
    w = report["workload"]
    api = report["api_estimates"]
    rec = report["recommendation"]
    print(
        f"=== AI Coding Quota vs API Break-Even ({w['daily_prompts']} prompts/day x {w['workdays_per_month']}d = {w['monthly_prompts']} prompts/mo) ==="
    )
    print(
        f"Monthly Volume : {w['monthly_input_tokens_m']:.2f}M input tokens + {w['monthly_output_tokens_m']:.2f}M output tokens ({w['api_model']})"
    )
    print(
        f"API Spend      : ${api['uncached_monthly_usd']:.2f}/mo uncached | "
        f"${api['cached_monthly_usd']:.2f}/mo with {int(w['cache_hit_ratio']*100)}% prompt cache"
    )
    print(
        f"Optimal Choice : {rec['optimal_strategy']} (${rec['optimal_monthly_usd']:.2f}/mo)\n"
    )
    header = (
        f"{'Flat Subscription Tier':<46} {'USD/mo':>8} {'Fits?':>6} "
        f"{'BE Prompts/d':>13} {'Savings vs API':>15}"
    )
    print(header)
    print("-" * len(header))
    for row in report["flat_plan_comparisons"]:
        fits = "YES" if row["fits_workload_without_throttling"] else "NO"
        sav = row["monthly_savings_vs_cached_api_usd"]
        sav_str = f"+${sav:.2f}" if sav >= 0 else f"-${abs(sav):.2f}"
        print(
            f"{row['plan']:<46} ${row['monthly_usd']:>7.2f} {fits:>6} "
            f"{row['breakeven_daily_prompts_vs_cached_api']:>13.1f} {sav_str:>15}"
        )


def _print_plans_table(doc: dict, plans: list[dict]) -> None:
    print(
        f"=== {doc['dataset']} (verified={doc['last_verified']}, source={doc.get('_loaded_from')}, count={len(plans)}) ==="
    )
    header = f"{'Provider':<13} {'Product':<24} {'Tier':<18} {'USD/mo':>8}  {'Quota Model'}"
    print(header)
    print("-" * len(header))
    for p in plans:
        print(
            f"{p['provider']:<13} {p['product']:<24} {p['tier']:<18} "
            f"${float(p['monthly_usd']):>7.2f}  {p['quota_model'][:48]}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-cost-bench",
        description="Benchmark Cloud GPU VRAM rentals (H100/H200/A100/L4/Colab CCU) and flat AI coding quotas vs API token costs.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gpu = sub.add_parser("gpu", help="Rank Cloud GPU & Colab CCU options for a target VRAM & runtime")
    p_gpu.add_argument("--vram", type=int, default=80, help="Minimum GPU VRAM in GB (default: 80)")
    p_gpu.add_argument("--hours", type=float, default=160.0, help="Monthly active GPU hours (default: 160)")
    p_gpu.add_argument("--arch", default=None, help="Optional GPU architecture filter (Hopper, Ampere, Ada, Blackwell)")
    p_gpu.add_argument("--max-hourly-usd", type=float, default=None, help="Maximum $/hr filter")
    p_gpu.add_argument("--model-params-b", type=float, default=70.0, help="LLM size in billions of parameters (default: 70)")
    p_gpu.add_argument("--precision", choices=sorted(PRECISION_BYTES), default="fp8", help="Quantization precision (default: fp8)")
    p_gpu.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p_be = sub.add_parser("breakeven", help="Model metered API token spend vs flat 5h-rolling & monthly-pool coding plans")
    p_be.add_argument("--daily-prompts", type=int, default=120, help="Average coding/agent prompts per workday (default: 120)")
    p_be.add_argument("--avg-input-tokens", type=int, default=18000, help="Average input context tokens per prompt (default: 18000)")
    p_be.add_argument("--avg-output-tokens", type=int, default=1400, help="Average generated output tokens per prompt (default: 1400)")
    p_be.add_argument("--cache-hit-ratio", type=float, default=0.50, help="Prompt cache read hit ratio 0.0..0.98 (default: 0.50)")
    p_be.add_argument("--workdays", type=int, default=22, help="Active coding workdays per month (default: 22)")
    p_be.add_argument("--api-model", choices=sorted(API_MODEL_RATES), default="claude-sonnet-4-5", help="Reference frontier API model")
    p_be.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p_plans = sub.add_parser("plans", help="Query the verified 41-plan AI retail subscription dataset")
    p_plans.add_argument("--provider", default=None, help="Filter by provider name (e.g. Anthropic, OpenAI, Google, Anysphere)")
    p_plans.add_argument("--max-usd", type=float, default=None, help="Filter plans <= monthly USD")
    p_plans.add_argument("--live", action="store_true", help="Fetch latest dataset live from GitHub raw HTTPS endpoint")
    p_plans.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "gpu":
        report = evaluate_gpu_workload(
            min_vram_gb=args.vram,
            hours=args.hours,
            arch=args.arch,
            max_hourly_usd=args.max_hourly_usd,
            model_params_b=args.model_params_b,
            precision=args.precision,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_gpu_table(report)
        return 0

    if args.command == "breakeven":
        report = calculate_breakeven(
            daily_prompts=args.daily_prompts,
            avg_input_tokens=args.avg_input_tokens,
            avg_output_tokens=args.avg_output_tokens,
            cache_hit_ratio=args.cache_hit_ratio,
            workdays_per_month=args.workdays,
            api_model=args.api_model,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_breakeven_table(report)
        return 0

    if args.command == "plans":
        doc = load_ai_plans(live_refresh=args.live)
        rows = list(doc["plans"])
        if args.provider:
            needle = args.provider.strip().lower()
            rows = [r for r in rows if needle in r["provider"].lower() or needle in r["product"].lower()]
        if args.max_usd is not None:
            rows = [r for r in rows if float(r["monthly_usd"]) <= args.max_usd]
        if args.json:
            print(json.dumps({"dataset": doc["dataset"], "last_verified": doc["last_verified"], "count": len(rows), "plans": rows}, indent=2))
        else:
            _print_plans_table(doc, rows)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
