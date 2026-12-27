# AI Plan & Cloud GPU Compute Benchmarks (v2026.12.2)

Open, machine-readable USD benchmark datasets (**41 retail AI plans + 18 Cloud GPU & Colab CCU tiers = 59 verified entries**) and the zero-dependency **`ai-compute-cost-bench` (`ai-cost-bench`)** Python & Node.js CLI for modeling VRAM KV-cache capacity, H100/H200/A100/L4 rental economics, and flat coding subscription break-even thresholds.

- **Interactive Break-Even Calculator (Zero Signup):** [AI Plan & GPU Cost Calculator](https://buyaiplans.com/tools/ai-plan-cost-calculator)
- **Client-Side Web Crypto TOTP Utility:** [Free RFC 6238 2FA Authenticator](https://buyaiplans.com/tools/2fa-authenticator/)
- **Cloud GPU VRAM & CUDA Architecture Guides:** [ColabGPUHub Cloud GPU Benchmarks](https://colabgpuhub.com/gpu/vram-cost-per-gb-benchmark/)
- **Open-Source LLM Quantization & Agent Economics:** [AI Budget Guide Open-Source Research](https://aibudgetguide.com/open-source/coding-agent-cost/)

---

## Install & Run the `ai-cost-bench` CLI (`v2026.12.2`)

### Python (`pip` wheel from GitHub Release)

```bash
pip install https://github.com/buyaiplans/ai-plan-pricing-benchmarks/releases/download/v2026.12.2/ai_compute_cost_bench-2026.12.2-py3-none-any.whl

# Rank 80GB+ Cloud GPUs & Colab CCU pools for a 160-hour monthly workload
ai-cost-bench gpu --vram 80 --hours 160

# Compare 120 daily prompts (18K avg input tokens) against 5-hour rolling & monthly credit plans
ai-cost-bench breakeven --daily-prompts 120 --avg-input-tokens 18000
```

### Node.js (`npm` tarball / zero-dependency CLI)

```bash
node bin/ai-cost-bench.js gpu --vram 80 --hours 160
node bin/ai-cost-bench.js breakeven --daily-prompts 120 --avg-input-tokens 18000
```

---

## Verified Dataset Files (`last_verified: 2026-12-27`)

| File | Entries | Description |
| :--- | :---: | :--- |
| `ai_plans_2026.json` / `ai_plans_2026.csv` | `41` | Retail USD subscriptions across 11 AI coding, reasoning, voice, automation, and video platforms with 1:1 CSV/JSON parity |
| `cloud_gpus_2026.json` / `cloud_gpus_2026.csv` | `18` | Cloud GPU on-demand & CCU tiers (`H200 141GB`, `H100 SXM5/PCIe 80GB`, `A100 80GB/40GB`, `L40S 48GB`, `RTX 5090 32GB`, `L4 24GB`, `RTX 4090 24GB`) across RunPod, Vast.ai, Lambda, Modal, and Google Colab |

---

## Methodology: VRAM KV-Cache Headroom & Quota Reset Mechanics

### 1. Grouped-Query Attention (GQA) KV-Cache Footprint

For a decoder-only transformer with $L$ layers, $H_{kv}$ key-value heads, head dimension $D_h$, and scalar storage width $B$ bytes, per-token KV memory is:

$$M_{\text{token}} = 2 \times L \times H_{kv} \times D_h \times B$$

For a 70B GQA architecture ($L=80, H_{kv}=8, D_h=128$), FP8 KV storage requires `163,840` bytes/token (~5.0 GiB per 32K sequence), whereas BF16 requires ~10.0 GiB per 32K sequence. Moving from an 80GB H100 to a 141GB H200 SXM ($3.59/hr on RunPod Secure) eliminates `TP=2` tensor-parallel split overhead and unlocks 13 concurrent 32K FP8 sequences on a single accelerator.

### 2. Rolling 5-Hour Windows vs. Monthly Credit Pools

- **5-Hour Rolling Windows (Account-Isolated):** Claude Pro ($20/mo), Claude Max 5x ($100/mo), Claude Max 20x ($200/mo), Google AI Pro ($19.99/mo), and Google AI Ultra ($249.99/mo) replenish capacity every 5 hours per individual account.
- **Shared Family Media Pools vs. Isolated IDE Quotas:** On Google AI Ultra ($249.99/mo retail), Antigravity IDE 5-hour caps stay isolated per member account while 30 TB Drive storage and 25,000 Google Flow credits/mo are shared across the Family group.
- **Monthly Token / Credit Pools:** Cursor (`Pro $20` / `Pro+ $60` / `Ultra $200` / `Teams $40/seat`) and GitHub Copilot (`Pro $10` / `Pro+ $39`) draw from monthly usage pools better suited to concentrated weekend sprints.

---

## Validate Locally

```bash
python validate_dataset.py
PYTHONPATH=src pytest -q
node --test tests_node/cli.test.js
```

## License

MIT License (`LICENSE`). Operated by **Digital Access Labs LLC** (New Mexico, USA).
