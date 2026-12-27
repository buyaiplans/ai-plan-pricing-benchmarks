"""Core mathematical models and verified dataset loaders for ai-compute-cost-bench."""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent / "data"
LIVE_PLANS_RAW_URL = (
    "https://raw.githubusercontent.com/buyaiplans/ai-plan-pricing-benchmarks/main/ai_plans_2026.json"
)
USER_AGENT = "ai-compute-cost-bench/2026.12.2 (+https://github.com/buyaiplans/ai-plan-pricing-benchmarks)"

# Verified Dec 2026 frontier API token rates (USD per 1,000,000 tokens)
API_MODEL_RATES: dict[str, dict[str, float]] = {
    "claude-sonnet-4-5": {
        "input_per_1m": 3.00,
        "output_per_1m": 15.00,
        "cache_write_per_1m": 3.75,
        "cache_read_per_1m": 0.30,
    },
    "claude-opus-4-5": {
        "input_per_1m": 5.00,
        "output_per_1m": 25.00,
        "cache_write_per_1m": 6.25,
        "cache_read_per_1m": 0.50,
    },
    "gpt-5": {
        "input_per_1m": 1.25,
        "output_per_1m": 10.00,
        "cache_write_per_1m": 1.25,
        "cache_read_per_1m": 0.125,
    },
    "gemini-2.5-pro": {
        "input_per_1m": 1.25,
        "output_per_1m": 10.00,
        "cache_write_per_1m": 1.25,
        "cache_read_per_1m": 0.31,
    },
}

PRECISION_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.55,  # includes group-quantization scale/zero-point overhead
}

# Reference coding subscription profiles for break-even capacity comparison
CODING_FLAT_PLANS: list[dict[str, Any]] = [
    {
        "label": "GitHub Copilot Pro",
        "monthly_usd": 10.00,
        "quota_type": "monthly_pool",
        "sustainable_daily_prompts": 35,
        "sustainable_monthly_input_m": 8.0,
    },
    {
        "label": "Google AI Pro (Antigravity 2TB)",
        "monthly_usd": 19.99,
        "quota_type": "rolling_5h_window",
        "sustainable_daily_prompts": 55,
        "sustainable_monthly_input_m": 16.0,
    },
    {
        "label": "Claude Pro",
        "monthly_usd": 20.00,
        "quota_type": "rolling_5h_window",
        "sustainable_daily_prompts": 50,
        "sustainable_monthly_input_m": 15.0,
    },
    {
        "label": "Cursor Pro",
        "monthly_usd": 20.00,
        "quota_type": "monthly_pool",
        "sustainable_daily_prompts": 50,
        "sustainable_monthly_input_m": 14.0,
    },
    {
        "label": "Cursor Pro+",
        "monthly_usd": 60.00,
        "quota_type": "monthly_pool",
        "sustainable_daily_prompts": 140,
        "sustainable_monthly_input_m": 42.0,
    },
    {
        "label": "Claude Max 5x",
        "monthly_usd": 100.00,
        "quota_type": "rolling_5h_window",
        "sustainable_daily_prompts": 220,
        "sustainable_monthly_input_m": 75.0,
    },
    {
        "label": "Claude Max 20x",
        "monthly_usd": 200.00,
        "quota_type": "rolling_5h_window",
        "sustainable_daily_prompts": 800,
        "sustainable_monthly_input_m": 280.0,
    },
    {
        "label": "Cursor Ultra",
        "monthly_usd": 200.00,
        "quota_type": "monthly_pool",
        "sustainable_daily_prompts": 750,
        "sustainable_monthly_input_m": 260.0,
    },
    {
        "label": "ChatGPT Pro",
        "monthly_usd": 200.00,
        "quota_type": "rolling_flagship",
        "sustainable_daily_prompts": 750,
        "sustainable_monthly_input_m": 250.0,
    },
    {
        "label": "Google AI Ultra (Antigravity + 30TB + 25K Flow)",
        "monthly_usd": 249.99,
        "quota_type": "rolling_5h_isolated_plus_family_pool",
        "sustainable_daily_prompts": 850,
        "sustainable_monthly_input_m": 300.0,
    },
]


def load_ai_plans(live_refresh: bool = False, timeout: float = 8.0) -> dict[str, Any]:
    """Load the verified 41-plan AI subscription dataset locally or via live GitHub raw fetch."""
    if live_refresh:
        req = urllib.request.Request(LIVE_PLANS_RAW_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            payload["_loaded_from"] = "live_github_raw"
            return payload

    local_path = DATA_DIR / "ai_plans_2026.json"
    payload = json.loads(local_path.read_text(encoding="utf-8"))
    payload["_loaded_from"] = "packaged_local"
    return payload


def load_cloud_gpus() -> dict[str, Any]:
    """Load the verified 18-SKU Cloud GPU & Colab CCU benchmark dataset."""
    local_path = DATA_DIR / "cloud_gpus_2026.json"
    return json.loads(local_path.read_text(encoding="utf-8"))


def estimate_vram_footprint(
    model_params_b: float = 70.0,
    precision: str = "fp8",
    context_tokens: int = 32768,
) -> dict[str, float]:
    """Estimate LLM weight VRAM + per-sequence GQA KV-cache VRAM in GB.

    Assumes modern 70B-class GQA ratio (~0.32 MB per 1K tokens in FP16, scaled by precision)
    plus 8% CUDA context / activation workspace overhead.
    """
    prec = precision.lower()
    if prec not in PRECISION_BYTES:
        raise ValueError(f"Unsupported precision {precision!r}. Choose from {sorted(PRECISION_BYTES)}")
    bytes_per_elem = PRECISION_BYTES[prec]
    weights_gb = model_params_b * bytes_per_elem * 1.08
    # GQA KV cache scaling relative to 70B (80 layers, 8 kv heads, 128 head_dim -> 163,840 elems/token)
    kv_elems_per_token = 163840.0 * (model_params_b / 70.0) ** 0.75
    kv_bytes_per_seq = kv_elems_per_token * max(bytes_per_elem, 1.0) * context_tokens
    kv_gb_per_seq = kv_bytes_per_seq / (1024**3)
    return {
        "model_params_b": round(model_params_b, 2),
        "precision": prec,
        "weights_with_overhead_gb": round(weights_gb, 2),
        "kv_gb_per_32k_seq": round(kv_gb_per_seq, 3),
        "context_tokens": int(context_tokens),
    }


def evaluate_gpu_workload(
    min_vram_gb: int = 80,
    hours: float = 160.0,
    arch: str | None = None,
    max_hourly_usd: float | None = None,
    model_params_b: float = 70.0,
    precision: str = "fp8",
) -> dict[str, Any]:
    """Filter and rank Cloud GPU & Colab CCU options for a target VRAM and monthly runtime."""
    if min_vram_gb < 1:
        raise ValueError("min_vram_gb must be >= 1")
    if hours <= 0:
        raise ValueError("hours must be > 0")

    gpu_doc = load_cloud_gpus()
    footprint = estimate_vram_footprint(model_params_b=model_params_b, precision=precision)
    candidates: list[dict[str, Any]] = []

    for row in gpu_doc["gpus"]:
        if int(row["vram_gb"]) < min_vram_gb:
            continue
        if arch and row["arch"].lower() != arch.strip().lower():
            continue
        hourly = float(row["hourly_usd"])
        if max_hourly_usd is not None and hourly > max_hourly_usd:
            continue

        vram_gb = int(row["vram_gb"])
        tflops = float(row["bf16_tflops"])
        ccu_rate = row.get("colab_ccu_per_hr")

        if ccu_rate is not None:
            total_ccu = float(ccu_rate) * hours
            # Model Colab Pro+ ($49.99/mo includes 500 CCU) + $10 per additional 100 CCU block
            extra_ccu = max(0.0, total_ccu - 500.0)
            extra_blocks = math.ceil(extra_ccu / 100.0)
            colab_pro_plus_total_usd = 49.99 + extra_blocks * 10.00
            paygo_total_usd = hourly * hours
            effective_total_usd = min(colab_pro_plus_total_usd, paygo_total_usd)
            ccu_summary = f"{total_ccu:.1f} CCU ({extra_blocks} top-up blocks over Pro+ 500 CCU)"
        else:
            effective_total_usd = hourly * hours
            ccu_summary = "Dedicated $/hr"

        kv_headroom_gb = vram_gb - footprint["weights_with_overhead_gb"]
        fits_single_gpu = kv_headroom_gb >= footprint["kv_gb_per_32k_seq"]
        max_32k_concurrency = (
            int(kv_headroom_gb // footprint["kv_gb_per_32k_seq"]) if fits_single_gpu else 0
        )

        candidates.append(
            {
                "sku_id": row["sku_id"],
                "provider": row["provider"],
                "gpu_model": row["gpu_model"],
                "tier_type": row["tier_type"],
                "arch": row["arch"],
                "vram_gb": vram_gb,
                "mem_bw_tbps": float(row["mem_bw_tbps"]),
                "bf16_tflops": tflops,
                "hourly_usd": round(hourly, 4),
                "total_cost_usd": round(effective_total_usd, 2),
                "usd_per_gb_vram_hr": round(hourly / vram_gb, 4),
                "usd_per_pflop_hr": round((hourly / tflops) * 1000.0, 4),
                "fits_single_gpu": fits_single_gpu,
                "max_concurrent_32k_seqs": max_32k_concurrency,
                "billing_detail": ccu_summary,
            }
        )

    candidates.sort(key=lambda item: (item["total_cost_usd"], -item["bf16_tflops"]))
    return {
        "query": {
            "min_vram_gb": min_vram_gb,
            "hours": hours,
            "arch": arch,
            "max_hourly_usd": max_hourly_usd,
        },
        "workload_footprint": footprint,
        "matched_count": len(candidates),
        "cheapest_option": candidates[0] if candidates else None,
        "results": candidates,
    }


def calculate_breakeven(
    daily_prompts: int = 120,
    avg_input_tokens: int = 18000,
    avg_output_tokens: int = 1400,
    cache_hit_ratio: float = 0.50,
    workdays_per_month: int = 22,
    api_model: str = "claude-sonnet-4-5",
) -> dict[str, Any]:
    """Compare metered API spend (with prompt caching) against flat AI coding tiers."""
    if daily_prompts < 0:
        raise ValueError("daily_prompts must be >= 0")
    if avg_input_tokens < 0 or avg_output_tokens < 0:
        raise ValueError("token counts must be >= 0")
    if not (0.0 <= cache_hit_ratio <= 0.98):
        raise ValueError("cache_hit_ratio must be in [0.0, 0.98]")
    if workdays_per_month < 1 or workdays_per_month > 31:
        raise ValueError("workdays_per_month must be between 1 and 31")
    if api_model not in API_MODEL_RATES:
        raise ValueError(f"Unsupported api_model {api_model!r}. Choose from {sorted(API_MODEL_RATES)}")

    rates = API_MODEL_RATES[api_model]
    monthly_prompts = daily_prompts * workdays_per_month
    total_input_tokens = monthly_prompts * avg_input_tokens
    total_output_tokens = monthly_prompts * avg_output_tokens

    input_m = total_input_tokens / 1_000_000.0
    output_m = total_output_tokens / 1_000_000.0

    # Uncached pure pay-as-you-go API cost
    uncached_api_usd = input_m * rates["input_per_1m"] + output_m * rates["output_per_1m"]

    # Prompt-cached API cost: assume 8% of input is cache-write setup, cache_hit_ratio is cache-read,
    # and remaining fraction is standard uncached dynamic turn input.
    write_share = 0.08 if cache_hit_ratio > 0 else 0.0
    read_share = min(cache_hit_ratio, 1.0 - write_share)
    fresh_share = max(0.0, 1.0 - write_share - read_share)

    effective_input_rate_per_1m = (
        fresh_share * rates["input_per_1m"]
        + write_share * rates["cache_write_per_1m"]
        + read_share * rates["cache_read_per_1m"]
    )
    cached_api_usd = input_m * effective_input_rate_per_1m + output_m * rates["output_per_1m"]

    cost_per_prompt_cached = (
        (avg_input_tokens / 1_000_000.0) * effective_input_rate_per_1m
        + (avg_output_tokens / 1_000_000.0) * rates["output_per_1m"]
    )

    plan_comparisons: list[dict[str, Any]] = []
    recommended_plan: dict[str, Any] | None = None

    for plan in CODING_FLAT_PLANS:
        fits_quota = (
            daily_prompts <= plan["sustainable_daily_prompts"]
            and input_m <= plan["sustainable_monthly_input_m"]
        )
        breakeven_daily_prompts = (
            round(plan["monthly_usd"] / (cost_per_prompt_cached * workdays_per_month), 1)
            if cost_per_prompt_cached > 0
            else 0.0
        )
        monthly_savings_vs_cached_api = round(cached_api_usd - plan["monthly_usd"], 2)
        row = {
            "plan": plan["label"],
            "monthly_usd": plan["monthly_usd"],
            "quota_type": plan["quota_type"],
            "fits_workload_without_throttling": fits_quota,
            "breakeven_daily_prompts_vs_cached_api": breakeven_daily_prompts,
            "monthly_savings_vs_cached_api_usd": monthly_savings_vs_cached_api,
            "verdict": (
                "CHEAPER_THAN_API"
                if (fits_quota and monthly_savings_vs_cached_api > 0)
                else ("THROTTLE_RISK_UPGRADE_TIER" if not fits_quota else "API_IS_CHEAPER")
            ),
        }
        plan_comparisons.append(row)
        if fits_quota and recommended_plan is None:
            recommended_plan = row

    best_strategy = "PAYG_CACHED_API"
    best_monthly_usd = round(cached_api_usd, 2)
    if recommended_plan and recommended_plan["monthly_usd"] < cached_api_usd:
        best_strategy = f"FLAT_PLAN ({recommended_plan['plan']})"
        best_monthly_usd = recommended_plan["monthly_usd"]

    return {
        "workload": {
            "daily_prompts": daily_prompts,
            "workdays_per_month": workdays_per_month,
            "monthly_prompts": monthly_prompts,
            "avg_input_tokens": avg_input_tokens,
            "avg_output_tokens": avg_output_tokens,
            "monthly_input_tokens_m": round(input_m, 3),
            "monthly_output_tokens_m": round(output_m, 3),
            "cache_hit_ratio": cache_hit_ratio,
            "api_model": api_model,
        },
        "api_estimates": {
            "uncached_monthly_usd": round(uncached_api_usd, 2),
            "cached_monthly_usd": round(cached_api_usd, 2),
            "effective_input_usd_per_1m": round(effective_input_rate_per_1m, 4),
            "cost_per_prompt_cached_usd": round(cost_per_prompt_cached, 5),
        },
        "recommendation": {
            "optimal_strategy": best_strategy,
            "optimal_monthly_usd": best_monthly_usd,
            "lowest_fitting_flat_plan": recommended_plan["plan"] if recommended_plan else "Multi-Seat / API",
        },
        "flat_plan_comparisons": plan_comparisons,
    }
