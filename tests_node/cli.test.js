"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const path = require("node:path");

const {
  loadAiPlansLocal,
  loadAiPlansLive,
  loadCloudGpus,
  evaluateGpuWorkload,
  calculateBreakeven
} = require("../lib/index.js");

const CLI_PATH = path.resolve(__dirname, "..", "bin", "ai-cost-bench.js");

test("packaged datasets contain 59 verified plans and Cloud GPUs", () => {
  const plans = loadAiPlansLocal();
  const gpus = loadCloudGpus();
  assert.equal(plans.plans.length, 41);
  assert.equal(gpus.gpus.length, 18);
});

test("ai-cost-bench gpu --vram 80 --hours 160 runs cleanly", () => {
  const raw = execFileSync(process.execPath, [CLI_PATH, "gpu", "--vram", "80", "--hours", "160", "--json"], {
    encoding: "utf8"
  });
  const parsed = JSON.parse(raw);
  assert.ok(parsed.matched_count >= 10);
  assert.ok(parsed.cheapest_option.vram_gb >= 80);
});

test("ai-cost-bench breakeven --daily-prompts 120 --avg-input-tokens 18000 matches Python parity", () => {
  const pyStyle = calculateBreakeven({ dailyPrompts: 120, avgInputTokens: 18000 });
  assert.equal(pyStyle.workload.monthly_prompts, 2640);
  assert.equal(pyStyle.workload.monthly_input_tokens_m, 47.52);
  assert.match(pyStyle.recommendation.optimal_strategy, /Claude Max 5x/);

  const raw = execFileSync(
    process.execPath,
    [CLI_PATH, "breakeven", "--daily-prompts", "120", "--avg-input-tokens", "18000"],
    { encoding: "utf8" }
  );
  assert.match(raw, /AI Coding Quota vs API Break-Even/);
});

test("live GitHub raw dataset fetch succeeds over HTTPS", async () => {
  const live = await loadAiPlansLive(10000);
  assert.equal(live._loaded_from, "live_github_raw");
  assert.ok(live.plans.length >= 41);
});
