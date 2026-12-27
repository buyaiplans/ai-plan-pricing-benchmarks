#!/usr/bin/env node
"use strict";

const {
  VERSION,
  loadAiPlansLocal,
  loadAiPlansLive,
  evaluateGpuWorkload,
  calculateBreakeven
} = require("../lib/index.js");

function parseArgs(argv) {
  const args = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (token.startsWith("--")) {
      const key = token.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith("--")) {
        args[key] = true;
      } else {
        args[key] = next;
        i++;
      }
    } else {
      args._.push(token);
    }
  }
  return args;
}

async function runCli(argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  if (args.version) {
    console.log(`ai-cost-bench ${VERSION}`);
    return 0;
  }
  const cmd = args._[0];
  if (!cmd || args.help) {
    console.log("Usage: ai-cost-bench <gpu|breakeven|plans> [options]");
    console.log("  gpu       --vram 80 --hours 160 [--arch Hopper] [--precision fp8] [--json]");
    console.log("  breakeven --daily-prompts 120 --avg-input-tokens 18000 [--api-model claude-sonnet-4-5] [--json]");
    console.log("  plans     [--provider Anthropic] [--max-usd 100] [--live] [--json]");
    return cmd ? 0 : 1;
  }

  if (cmd === "gpu") {
    const report = evaluateGpuWorkload({
      minVramGb: args.vram !== undefined ? Number(args.vram) : 80,
      hours: args.hours !== undefined ? Number(args.hours) : 160,
      arch: args.arch || null,
      maxHourlyUsd: args["max-hourly-usd"] !== undefined ? Number(args["max-hourly-usd"]) : null,
      modelParamsB: args["model-params-b"] !== undefined ? Number(args["model-params-b"]) : 70,
      precision: args.precision || "fp8"
    });
    if (args.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(`=== Cloud GPU & Colab CCU Benchmark (min_vram=${report.query.min_vram_gb}GB, hours=${report.query.hours}h) ===`);
      for (const r of report.results) {
        console.log(`${r.provider.padEnd(13)} ${r.gpu_model.padEnd(23)} ${String(r.vram_gb + "GB").padStart(6)}  $${r.hourly_usd.toFixed(2)}/hr  $${r.total_cost_usd.toFixed(2)} total  32K_seqs=${r.max_concurrent_32k_seqs}`);
      }
    }
    return 0;
  }

  if (cmd === "breakeven") {
    const report = calculateBreakeven({
      dailyPrompts: args["daily-prompts"] !== undefined ? Number(args["daily-prompts"]) : 120,
      avgInputTokens: args["avg-input-tokens"] !== undefined ? Number(args["avg-input-tokens"]) : 18000,
      avgOutputTokens: args["avg-output-tokens"] !== undefined ? Number(args["avg-output-tokens"]) : 1400,
      cacheHitRatio: args["cache-hit-ratio"] !== undefined ? Number(args["cache-hit-ratio"]) : 0.5,
      workdaysPerMonth: args.workdays !== undefined ? Number(args.workdays) : 22,
      apiModel: args["api-model"] || "claude-sonnet-4-5"
    });
    if (args.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(`=== AI Coding Quota vs API Break-Even (${report.workload.monthly_prompts} prompts/mo) ===`);
      console.log(`Cached API: $${report.api_estimates.cached_monthly_usd.toFixed(2)}/mo | Optimal: ${report.recommendation.optimal_strategy} ($${report.recommendation.optimal_monthly_usd.toFixed(2)}/mo)`);
      for (const p of report.flat_plan_comparisons) {
        console.log(`  ${p.plan.padEnd(46)} $${p.monthly_usd.toFixed(2).padStart(6)}  fits=${String(p.fits_workload_without_throttling).padEnd(5)}  verdict=${p.verdict}`);
      }
    }
    return 0;
  }

  if (cmd === "plans") {
    const doc = args.live ? await loadAiPlansLive() : loadAiPlansLocal();
    let rows = doc.plans;
    if (args.provider) {
      const needle = String(args.provider).toLowerCase();
      rows = rows.filter((r) => r.provider.toLowerCase().includes(needle) || r.product.toLowerCase().includes(needle));
    }
    if (args["max-usd"] !== undefined) {
      const cap = Number(args["max-usd"]);
      rows = rows.filter((r) => Number(r.monthly_usd) <= cap);
    }
    if (args.json) {
      console.log(JSON.stringify({ dataset: doc.dataset, last_verified: doc.last_verified, count: rows.length, plans: rows }, null, 2));
    } else {
      console.log(`=== ${doc.dataset} (${rows.length} plans, verified ${doc.last_verified}) ===`);
      for (const r of rows) {
        console.log(`${r.provider.padEnd(13)} ${r.product.padEnd(24)} ${r.tier.padEnd(18)} $${Number(r.monthly_usd).toFixed(2)}`);
      }
    }
    return 0;
  }

  console.error(`Unknown subcommand: ${cmd}`);
  return 1;
}

if (require.main === module) {
  runCli().then((code) => process.exit(code)).catch((err) => {
    console.error(err.message || err);
    process.exit(1);
  });
}

module.exports = { runCli };
