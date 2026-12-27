#!/usr/bin/env python3
"""Validate parity, schema, URLs, and hygiene for AI Plan Pricing Benchmarks 2026."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
JSON_PATH = ROOT / "ai_plans_2026.json"
CSV_PATH = ROOT / "ai_plans_2026.csv"

EXPECTED_PLAN_COUNT = 41
EXPECTED_CSV_FIELDS = [
    "provider",
    "product",
    "tier",
    "monthly_usd",
    "storage",
    "quota_model",
    "billing_note",
]
REQUIRED_TOP_LEVEL_KEYS = [
    "dataset",
    "publisher",
    "operator",
    "source_url",
    "calculator_url",
    "last_verified",
    "currency",
    "plans",
]
REQUIRED_ROW_TEXT_KEYS = [
    "provider",
    "product",
    "tier",
    "storage",
    "quota_model",
    "billing_note",
]

# SHA-256 24-char prefixes of restricted internal/cross-ecosystem n-grams
# (stored hashed so no unrelated domains or internal tooling names appear in public source control).
FORBIDDEN_TOKEN_DIGESTS: frozenset[str] = frozenset(
    {
        "0e3ccb08cd8dea9de595c8a0",
        "1b798e288ee1f783923482db",
        "25b9a75d7a361b179f618909",
        "2af76264419c6240af124fd5",
        "32dab8457e8a498a2223e71c",
        "34cffb01f7d63cd71c8d49c8",
        "4b37f5dbe9e804d5fe4f2a9f",
        "51957f7718dbdea1d5a3258a",
        "572610511ddd3d246f3125c8",
        "59c1c509f7da1c885a01e57a",
        "5fc1fd1fd9b6da682903b9fb",
        "69e3c15eb7245eb6dfa78569",
        "7c8adbe720645953e159758e",
        "7dbe13a4c193dccdc9a9fdef",
        "842223efbff68c8c11a92fce",
        "8f4767ded8e22737b374c14e",
        "94af959e42679d47341ac622",
        "9987e6bb220b06eeb9fddd2f",
        "a916468b48b9b86e94d4ea51",
        "b265a81c31d4a8392846f1c6",
        "b3bc72d475f6be65d3f78733",
        "b5e5e501105335a6498def7b",
        "b6192687f029e8b79ca37e68",
        "bb17003ba356b2a90e55c9db",
        "bc0206d1dbd4b26138cb8dd4",
        "d0887fb64bf88d33ee9af496",
        "d52336e97c2e2a5d2f79102b",
        "dafa4ab4dcf9f58e0154f685",
        "dcf248ae08fc9a5fabc104e7",
        "e0be8bc64bd1687755ffa37c",
        "eb941453509044ad3525d18d",
        "f402f5fa9a13b65faad04b91",
        "f493ee7c709ba953f1e570c9",
    }
)

TEXT_EXTENSIONS = {".json", ".csv", ".md", ".yml", ".yaml", ".txt", ".py", ".ps1", ""}
WORD_TOKEN_RE = re.compile(r"[\w']+", flags=re.UNICODE)
URL_RE = re.compile(r"https?://[^\s)>\"',]+")


def is_valid_https_url(value: str) -> bool:
    """Return True if value is a well-formed HTTPS URL with a network location."""
    parsed = urlparse(value.strip())
    return parsed.scheme == "https" and bool(parsed.netloc) and "." in parsed.netloc


def normalize_usd(value: Any) -> float:
    """Convert a JSON/CSV USD value to float for strict numeric comparison."""
    try:
        amount = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid monthly_usd value: {value!r}") from exc
    if amount < 0:
        raise ValueError(f"Negative monthly_usd value not allowed: {amount}")
    return round(amount, 4)


def scan_repo_files(errors: list[str]) -> int:
    """Scan all repository text files (including validator & scripts) against hashed restricted n-grams."""
    scanned = 0

    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in {".git", "__pycache__"} for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue

        scanned += 1
        rel = path.relative_to(ROOT)
        text = path.read_text(encoding="utf-8", errors="strict")
        tokens = WORD_TOKEN_RE.findall(text.lower())

        for size in (1, 2, 3):
            for idx in range(len(tokens) - size + 1):
                phrase = " ".join(tokens[idx : idx + size])
                digest = hashlib.sha256(phrase.encode("utf-8")).hexdigest()[:24]
                if digest in FORBIDDEN_TOKEN_DIGESTS:
                    errors.append(f"Restricted token digest {digest} matched in {rel}")

        # Verify any URL found inside structured data is HTTPS
        if path.suffix.lower() in {".json", ".csv"}:
            for match in URL_RE.findall(text):
                if not is_valid_https_url(match):
                    errors.append(f"Non-HTTPS or invalid URL {match!r} found in {rel}")

    return scanned


def validate() -> int:
    errors: list[str] = []

    if not JSON_PATH.is_file():
        print(f"FAIL: Missing {JSON_PATH.name}", file=sys.stderr)
        return 1
    if not CSV_PATH.is_file():
        print(f"FAIL: Missing {CSV_PATH.name}", file=sys.stderr)
        return 1

    try:
        data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"FAIL: Invalid JSON in {JSON_PATH.name}: {exc}", file=sys.stderr)
        return 1

    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in data or data[key] in (None, ""):
            errors.append(f"Missing or empty top-level JSON key: {key!r}")

    if data.get("currency") != "USD":
        errors.append(f"Expected currency 'USD', got {data.get('currency')!r}")

    for url_key in ("source_url", "calculator_url"):
        val = str(data.get(url_key, ""))
        if not is_valid_https_url(val):
            errors.append(f"Invalid HTTPS URL for top-level key {url_key!r}: {val!r}")

    last_verified = str(data.get("last_verified", ""))
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", last_verified):
        errors.append(f"Invalid ISO date format for last_verified: {last_verified!r}")

    json_plans = data.get("plans")
    if not isinstance(json_plans, list):
        errors.append("Top-level 'plans' must be a JSON array.")
        json_plans = []

    with CSV_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        csv_fieldnames = list(reader.fieldnames or [])
        csv_rows = list(reader)

    if csv_fieldnames != EXPECTED_CSV_FIELDS:
        errors.append(f"CSV header mismatch: expected {EXPECTED_CSV_FIELDS}, got {csv_fieldnames}")

    if len(json_plans) != EXPECTED_PLAN_COUNT:
        errors.append(f"JSON plan count mismatch: expected {EXPECTED_PLAN_COUNT}, got {len(json_plans)}")
    if len(csv_rows) != EXPECTED_PLAN_COUNT:
        errors.append(f"CSV row count mismatch: expected {EXPECTED_PLAN_COUNT}, got {len(csv_rows)}")
    if len(json_plans) != len(csv_rows):
        errors.append(f"JSON/CSV count mismatch: JSON={len(json_plans)} vs CSV={len(csv_rows)}")

    seen_keys: set[tuple[str, str, str]] = set()
    providers: set[str] = set()

    for idx, (j_row, c_row) in enumerate(zip(json_plans, csv_rows), start=1):
        if not isinstance(j_row, dict):
            errors.append(f"Row {idx}: JSON entry is not an object")
            continue

        if set(j_row.keys()) != set(EXPECTED_CSV_FIELDS):
            errors.append(f"Row {idx}: JSON keys {sorted(j_row.keys())} != {sorted(EXPECTED_CSV_FIELDS)}")

        for key in REQUIRED_ROW_TEXT_KEYS:
            j_val = str(j_row.get(key, "")).strip()
            c_val = str(c_row.get(key, "")).strip()
            if not j_val:
                errors.append(f"Row {idx}: Empty JSON field {key!r}")
            if not c_val:
                errors.append(f"Row {idx}: Empty CSV field {key!r}")
            if j_val != c_val:
                errors.append(f"Row {idx}: Field {key!r} mismatch (JSON={j_val!r} vs CSV={c_val!r})")

        try:
            j_usd = normalize_usd(j_row.get("monthly_usd"))
            c_usd = normalize_usd(c_row.get("monthly_usd"))
            if j_usd != c_usd:
                errors.append(f"Row {idx}: monthly_usd mismatch (JSON={j_usd} vs CSV={c_usd})")
        except ValueError as exc:
            errors.append(f"Row {idx}: {exc}")

        for key, value in j_row.items():
            if "url" in key.lower() and value not in (None, ""):
                if not is_valid_https_url(str(value)):
                    errors.append(f"Row {idx}: Invalid HTTPS URL in JSON {key!r}: {value!r}")
        for key, value in c_row.items():
            if "url" in key.lower() and value not in (None, ""):
                if not is_valid_https_url(str(value)):
                    errors.append(f"Row {idx}: Invalid HTTPS URL in CSV {key!r}: {value!r}")

        plan_key = (
            str(j_row.get("provider", "")).strip(),
            str(j_row.get("product", "")).strip(),
            str(j_row.get("tier", "")).strip(),
        )
        if plan_key in seen_keys:
            errors.append(f"Row {idx}: Duplicate plan entry {plan_key!r}")
        seen_keys.add(plan_key)
        providers.add(plan_key[0])

    scanned_files = scan_repo_files(errors)

    if errors:
        print(f"FAIL: {len(errors)} validation error(s) detected:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"PASS: {len(json_plans)} JSON plans == {len(csv_rows)} CSV rows | "
        f"{len(providers)} providers | last_verified={last_verified} | "
        f"scanned={scanned_files} repo files | 0 leaks | 0 URL/schema errors"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(validate())
