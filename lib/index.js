"use strict";

const fs = require("node:fs");
const https = require("node:https");
const path = require("node:path");

const VERSION = "2026.12.2";
const DATA_DIR = path.resolve(__dirname, "..", "src", "ai_compute_cost_bench", "data");
const LIVE_PLANS_RAW_URL =
  "https://raw.githubusercontent.com/buyaiplans/ai-plan-pricing-benchmarks/main/ai_plans_2026.json";

const API_MODEL_RATES = {
  "claude-sonnet-4-5": { input_per_1m: 3.0, output_per_1m: 15.0, cache_write_per_1m: 3.75, cache_read_per_1m: 0.3 },
  "claude-opus-4-5": { input_per_1m: 5.0, output_per_1m: 25.0, cache_write_per_1m: 6.25, cache_read_per_1m: 0.5 },
  "gpt-5": { input_per_1m: 1.25, output_per_1m: 10.0, cache_write_per_1m: 1.25, cache_read_per_1m: 0.125 },
  "gemini-2.5-pro": { input_per_1m: 1.25, output_per_1m: 10.0, cache_write_per_1m: 1.25, cache_read_per_1m: 0.31 }
};

const PRECISION_BYTES = {
  fp32: 4.0,
  fp16: 2.0,
  bf16: 2.0,
  fp8: 1.0,
  int8: 1.0,
  int4: 0.55
};

const CODING_FLAT_PLANS = [
  { label: "GitHub Copilot Pro", monthly_usd: 10.0, quota_type: "monthly_pool", sustainable_daily_prompts: 35, sustainable_monthly_input_m: 8.0 },
  { label: "Google AI Pro (Antigravity 2TB)", monthly_usd: 19.99, quota_type: "rolling_5h_window", sustainable_daily_prompts: 55, sustainable_monthly_input_m: 16.0 },
  { label: "Claude Pro", monthly_usd: 20.0, quota_type: "rolling_5h_window", sustainable_daily_prompts: 50, sustainable_monthly_input_m: 15.0 },
  { label: "Cursor Pro", monthly_usd: 20.0, quota_type: "monthly_pool", sustainable_daily_prompts: 50, sustainable_monthly_input_m: 14.0 },
  { label: "Cursor Pro+", monthly_usd: 60.0, quota_type: "monthly_pool", sustainable_daily_prompts: 140, sustainable_monthly_input_m: 42.0 },
  { label: "Claude Max 5x", monthly_usd: 100.0, quota_type: "rolling_5h_window", sustainable_daily_prompts: 220, sustainable_monthly_input_m: 75.0 },
  { label: "Claude Max 20x", monthly_usd: 200.0, quota_type: "rolling_5h_window", sustainable_daily_prompts: 800, sustainable_monthly_input_m: 280.0 },
  { label: "Cursor Ultra", monthly_usd: 200.0, quota_type: "monthly_pool", sustainable_daily_prompts: 750, sustainable_monthly_input_m: 260.0 },
  { label: "ChatGPT Pro", monthly_usd: 200.0, quota_type: "rolling_flagship", sustainable_daily_prompts: 750, sustainable_monthly_input_m: 250.0 },
  { label: "Google AI Ultra (Antigravity + 30TB + 25K Flow)", monthly_usd: 249.99, quota_type: "rolling_5h_isolated_plus_family_pool", sustainable_daily_prompts: 850, sustainable_monthly_input_m: 300.0 }
];

function loadAiPlansLocal() {
  const doc = JSON.parse(fs.readFileSync(path.join(DATA_DIR, "ai_plans_2026.json"), "utf8"));
  doc._loaded_from = "packaged_local";
  return doc;
}

function loadAiPlansLive(timeoutMs = 8000) {
  return new Promise((resolve, reject) => {
    const req = https.get(
      LIVE_PLANS_RAW_URL,
      { headers: { "User-Agent": `ai-compute-cost-bench/${VERSION}` }, timeout: timeoutMs },
      (res) => {
        if (res.statusCode !== 200) {
          res.resume();
          return reject(new Error(`HTTP ${res.statusCode}`));
        }
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => (body += chunk));
        res.on("end", () => {
          try {
            const doc = JSON.parse(body);
            doc._loaded_from = "live_github_raw";
            resolve(doc);
          } catch (err) {
            reject(err);
          }
        });
      }
    );
    req.on("error", reject);
    req.on("timeout", () => {
      req.destroy(new Error("Request timed out"));
    });
  });
}

function loadCloudGpus() {
  return JSON.parse(fs.readFileSync(path.join(DATA_DIR, "cloud_gpus_2026.json"), "utf8"));
}

function estimateVramFootprint(modelParamsB = 70.0, precision = "fp8", contextTokens = 32768) {
  const prec = String(precision).toLowerCase();
  if (!(prec in PRECISION_BYTES)) {
    throw new Error(`Unsupported precision: ${precision}`);
  }
  const bytesPerElem = PRECISION_BYTES[prec];
  const weightsGb = modelParamsB * bytesPerElem * 1.08;
  const kvElemsPerToken = 163840.0 * Math.pow(modelParamsB / 70.0, 0.75);
  const kvBytesPerSeq = kvElemsPerToken * Math.max(bytesPerElem, 1.0) * contextTokens;
  const kvGbPerSeq = kvBytesPerSeq / Math.pow(1024, 3);
  return {
    model_params_b: Number(modelParamsB.toFixed(2)),
    precision: prec,
    weights_with_overhead_gb: Number(weightsGb.toFixed(2)),
    kv_gb_per_32k_seq: Number(kvGbPerSeq.toFixed(3)),
    context_tokens: Number(contextTokens)
  };
}

function evaluateGpuWorkload({
  minVramGb = 80,
  hours = 160,
  arch = null,
  maxHourlyUsd = null,
  modelParamsB = 70,
  precision = "fp8"
} = {}) {
  if (minVramGb < 1) throw new Error("minVramGb must be >= 1");
  if (hours <= 0) throw new Error("hours must be > 0");

  const gpuDoc = loadCloudGpus();
  const footprint = estimateVramFootprint(modelParamsB, precision);
  const candidates = [];

  for (const row of gpuDoc.gpus) {
    if (row.vram_gb < minVramGb) continue;
    if (arch && row.arch.toLowerCase() !== String(arch).trim().toLowerCase()) continue;
    if (maxHourlyUsd !== null && row.hourly_usd > maxHourlyUsd) continue;

    let effectiveTotalUsd;
    let ccuSummary;
    if (row.colab_ccu_per_hr !== null && row.colab_ccu_per_hr !== undefined) {
      const totalCcu = row.colab_ccu_per_hr * hours;
      const extraCcu = Math.max(0, totalCcu - 500);
      const extraBlocks = Math.ceil(extraCcu / 100);
      const proPlusTotal = 49.99 + extraBlocks * 10.0;
      const paygoTotal = row.hourly_usd * hours;
      effectiveTotalUsd = Math.min(proPlusTotal, paygoTotal);
      ccuSummary = `${totalCcu.toFixed(1)} CCU (${extraBlocks} top-up blocks over Pro+ 500 CCU)`;
    } else {
      effectiveTotalUsd = row.hourly_usd * hours;
      ccuSummary = "Dedicated $/hr";
    }

    const kvHeadroomGb = row.vram_gb - footprint.weights_with_overhead_gb;
    const fitsSingleGpu = kvHeadroomGb >= footprint.kv_gb_per_32k_seq;
    const maxSeqs = fitsSingleGpu ? Math.floor(kvHeadroomGb / footprint.kv_gb_per_32k_seq) : 0;

    candidates.push({
      sku_id: row.sku_id,
      provider: row.provider,
      gpu_model: row.gpu_model,
      tier_type: row.tier_type,
      arch: row.arch,
      vram_gb: row.vram_gb,
      mem_bw_tbps: row.mem_bw_tbps,
      bf16_tflops: row.bf16_tflops,
      hourly_usd: Number(row.hourly_usd.toFixed(4)),
      total_cost_usd: Number(effectiveTotalUsd.toFixed(2)),
      usd_per_gb_vram_hr: Number((row.hourly_usd / row.vram_gb).toFixed(4)),
      usd_per_pflop_hr: Number(((row.hourly_usd / row.bf16_tflops) * 1000).toFixed(4)),
      fits_single_gpu: fitsSingleGpu,
      max_concurrent_32k_seqs: maxSeqs,
      billing_detail: ccuSummary
    });
  }

  candidates.sort((a, b) => a.total_cost_usd - b.total_cost_usd || b.bf16_tflops - a.bf16_tflops);
  return {
    query: { min_vram_gb: minVramGb, hours, arch, max_hourly_usd: maxHourlyUsd },
    workload_footprint: footprint,
    matched_count: candidates.length,
    cheapest_option: candidates[0] || null,
    results: candidates
  };
}

function calculateBreakeven({
  dailyPrompts = 120,
  avgInputTokens = 18000,
  avgOutputTokens = 1400,
  cacheHitRatio = 0.5,
  workdaysPerMonth = 22,
  apiModel = "claude-sonnet-4-5"
} = {}) {
  if (dailyPrompts < 0) throw new Error("dailyPrompts must be >= 0");
  if (avgInputTokens < 0 || avgOutputTokens < 0) throw new Error("tokens must be >= 0");
  if (cacheHitRatio < 0 || cacheHitRatio > 0.98) throw new Error("cacheHitRatio must be in [0, 0.98]");
  if (!(apiModel in API_MODEL_RATES)) throw new Error(`Unsupported apiModel: ${apiModel}`);

  const rates = API_MODEL_RATES[apiModel];
  const monthlyPrompts = dailyPrompts * workdaysPerMonth;
  const inputM = (monthlyPrompts * avgInputTokens) / 1_000_000;
  const outputM = (monthlyPrompts * avgOutputTokens) / 1_000_000;

  const uncachedApiUsd = inputM * rates.input_per_1m + outputM * rates.output_per_1m;
  const writeShare = cacheHitRatio > 0 ? 0.08 : 0.0;
  const readShare = Math.min(cacheHitRatio, 1.0 - writeShare);
  const freshShare = Math.max(0.0, 1.0 - writeShare - readShare);
  const effectiveInputRate =
    freshShare * rates.input_per_1m +
    writeShare * rates.cache_write_per_1m +
    readShare * rates.cache_read_per_1m;
  const cachedApiUsd = inputM * effectiveInputRate + outputM * rates.output_per_1m;
  const costPerPromptCached =
    (avgInputTokens / 1_000_000) * effectiveInputRate +
    (avgOutputTokens / 1_000_000) * rates.output_per_1m;

  let recommendedPlan = null;
  const comparisons = CODING_FLAT_PLANS.map((plan) => {
    const fitsQuota =
      dailyPrompts <= plan.sustainable_daily_prompts && inputM <= plan.sustainable_monthly_input_m;
    const beDaily =
      costPerPromptCached > 0
        ? Number((plan.monthly_usd / (costPerPromptCached * workdaysPerMonth)).toFixed(1))
        : 0;
    const savings = Number((cachedApiUsd - plan.monthly_usd).toFixed(2));
    const row = {
      plan: plan.label,
      monthly_usd: plan.monthly_usd,
      quota_type: plan.quota_type,
      fits_workload_without_throttling: fitsQuota,
      breakeven_daily_prompts_vs_cached_api: beDaily,
      monthly_savings_vs_cached_api_usd: savings,
      verdict: fitsQuota && savings > 0 ? "CHEAPER_THAN_API" : !fitsQuota ? "THROTTLE_RISK_UPGRADE_TIER" : "API_IS_CHEAPER"
    };
    if (fitsQuota && !recommendedPlan) recommendedPlan = row;
    return row;
  });

  let optimalStrategy = "PAYG_CACHED_API";
  let optimalUsd = Number(cachedApiUsd.toFixed(2));
  if (recommendedPlan && recommendedPlan.monthly_usd < cachedApiUsd) {
    optimalStrategy = `FLAT_PLAN (${recommendedPlan.plan})`;
    optimalUsd = recommendedPlan.monthly_usd;
  }

  return {
    workload: {
      daily_prompts: dailyPrompts,
      workdays_per_month: workdaysPerMonth,
      monthly_prompts: monthlyPrompts,
      avg_input_tokens: avgInputTokens,
      avg_output_tokens: avgOutputTokens,
      monthly_input_tokens_m: Number(inputM.toFixed(3)),
      monthly_output_tokens_m: Number(outputM.toFixed(3)),
      cache_hit_ratio: cacheHitRatio,
      api_model: apiModel
    },
    api_estimates: {
      uncached_monthly_usd: Number(uncachedApiUsd.toFixed(2)),
      cached_monthly_usd: Number(cachedApiUsd.toFixed(2)),
      effective_input_usd_per_1m: Number(effectiveInputRate.toFixed(4)),
      cost_per_prompt_cached_usd: Number(costPerPromptCached.toFixed(5))
    },
    recommendation: {
      optimal_strategy: optimalStrategy,
      optimal_monthly_usd: optimalUsd,
      lowest_fitting_flat_plan: recommendedPlan ? recommendedPlan.plan : "Multi-Seat / API"
    },
    flat_plan_comparisons: comparisons
  };
}

module.exports = {
  VERSION,
  API_MODEL_RATES,
  loadAiPlansLocal,
  loadAiPlansLive,
  loadCloudGpus,
  estimateVramFootprint,
  evaluateGpuWorkload,
  calculateBreakeven
};
