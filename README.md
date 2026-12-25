# AI Plan Pricing Benchmarks (2026)

Open, structured retail pricing and quota reference dataset covering 41 plans across 11 major AI coding, reasoning, research, voice, image, automation, and video platforms—maintained by [BuyAIPlans.com](https://buyaiplans.com/).

- **Interactive Break-Even Calculator:** [AI Plan & Quota Cost Calculator](https://buyaiplans.com/tools/ai-plan-cost-calculator)
- **Client-Side Security Utility:** [Free 2FA Authenticator (Web Crypto)](https://buyaiplans.com/tools/2fa-authenticator/)
- **Full Pricing Hub:** [BuyAIPlans.com USD Pricing](https://buyaiplans.com/pricing)
- **Guides & Breakdowns:** [BuyAIPlans.com Research Guides](https://buyaiplans.com/guides)

## Files

| File | Description |
| :--- | :--- |
| `ai_plans_2026.json` | Machine-readable JSON dataset with 41 verified retail USD entries, billing cadence, quota models, and storage limits (`last_verified: 2026-12-25`) |
| `ai_plans_2026.csv` | Spreadsheet-ready CSV mirror with strict 1:1 row and field parity against `ai_plans_2026.json` |

## Methodology & Scope

All entries reflect **official public retail pricing in USD** verified as of **December 25, 2026** (`last_verified: 2026-12-25`). Launch promotions (such as Google AI Ultra's introductory 3-month rate), annual billing discounts (e.g., Claude Pro, ElevenLabs, Runway), regional availability (ChatGPT Go), and local taxes vary at checkout—always confirm final charges on each provider's billing screen.

### Key Quota Architecture Distinctions Tracked

- **5-Hour Rolling Windows (Account-Isolated):** Claude Pro / Max 5x / Max 20x and Google AI Pro / Ultra (Antigravity IDE) replenish capacity on a rolling 5-hour cycle per individual account.
- **Shared Family Media Pools vs. Isolated Coding Quotas:** On Google AI Ultra ($249.99/mo retail), the 5-hour Antigravity IDE quota stays isolated per member account while 30 TB Drive storage and 25,000 Google Flow credits/mo are shared across the Family group.
- **Monthly Token / Credit Pools:** Cursor (Pro $20/mo, Pro+ $60/mo, Ultra $200/mo, Teams $40/user/mo), GitHub Copilot (Pro $10/mo, Pro+ $39/mo), ElevenLabs ($5–$99/mo), Runway ($15–$95/mo), and Kling AI ($10–$92/mo) meter monthly usage credits that expire or roll over by tier rules.

## Quick Summary (December 2026 Retail USD)

| Tool | Entry Tier | Core Paid Tier | High-Volume / Studio Tier |
| :--- | :--- | :--- | :--- |
| **ChatGPT (OpenAI)** | $0 (Free) / $8/mo (Go*) | $20/mo (Plus) | $200/mo (Pro) |
| **Claude & Claude Code** | $0 (Free) | $20/mo ($17/mo annual) (Pro) | $100/mo (Max 5x) · $200/mo (Max 20x) |
| **Google AI / Antigravity** | $0 (Starter, 15 GB) | $19.99/mo (AI Pro, 2 TB) | $249.99/mo ($124.99 3-mo launch*, 30 TB) |
| **Cursor (Anysphere)** | $0 (Hobby) | $20/mo (Pro) | $60/mo (Pro+) · $200/mo (Ultra) · $40/seat (Teams) |
| **GitHub Copilot** | $0 (Free) | $10/mo (Pro) | $39/mo (Pro+) |
| **Perplexity** | $0 (Free) | $20/mo (Pro) | $200/yr annual equivalent ($16.67/mo) |
| **ElevenLabs** | $0 (Free, non-commercial) | $5/mo annual ($6/mo monthly) (Starter) | $22/mo (Creator) · $99/mo (Pro) |
| **Midjourney** | $10/mo (Basic) | $30/mo (Standard) | $60/mo (Pro) · $120/mo (Mega) |
| **n8n** | ~$8/mo VPS (Self-Host) | ~$22/mo (Cloud Starter) | ~$55/mo (Cloud Pro) |
| **Runway** | $0 (125 one-time credits) | $15/mo (Standard, 625 credits) | $35/mo (Pro) · $95/mo (Max) |
| **Kling AI** | $0 (~66 daily credits) | $10/mo (Standard, 660 credits) | $37/mo (Pro) · $92/mo (Premier) |

## Quick Parity Check (Python)

```bash
python -c "import csv, json; j=json.load(open('ai_plans_2026.json')); c=list(csv.DictReader(open('ai_plans_2026.csv'))); assert len(j['plans'])==len(c); print('OK:', len(c), 'plans verified', j['last_verified'])"
```

## License

Data released under MIT License (`LICENSE`). Operated by **Digital Access Labs LLC** (New Mexico, USA).