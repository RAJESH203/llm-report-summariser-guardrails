"""
LLM Report Summariser with Guardrails - Rajesh Reddy portfolio project 3.

Idea in one line: never let a language model touch raw tables or invent
numbers. Python first computes a small, checked "fact pack" from the KPI
table. The summariser (template mode here, LLM API mode documented) may
only write from that fact pack. A separate validator then checks every
number, direction word and causal claim in the draft against the fact
pack before a human sees it.

Modes:
  template (default, used for all results in this repo): deterministic
    wording built only from fact-pack values. No API key needed, fully
    reproducible, and it proves the guardrail design end to end.
  api (documented, not run for the published results): build_prompt()
    returns the exact system and user prompts an LLM would receive, with
    the same fact pack and the same validator applied to its reply.
    No live API call is claimed anywhere in this project.

Synthetic data only. No employer or customer data.
Run: python3 summariser.py
"""
import hashlib
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261227
rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------- data
def generate_kpis():
    """24 months of synthetic monthly KPIs, Jan 2025 to Dec 2026."""
    months = pd.date_range("2025-01-01", periods=24, freq="MS")
    t = np.arange(24)
    seasonal = 1 + 0.08 * np.sin(2 * np.pi * (months.month - 1) / 12)
    orders = np.round((820 + 6 * t) * seasonal + rng.normal(0, 35, 24)).astype(int)
    aov = np.round(215 + 0.8 * t + rng.normal(0, 7, 24), 2)
    revenue = np.round(orders * aov, 2)
    conv = np.round(3.1 + 0.02 * t + rng.normal(0, 0.18, 24), 2)
    cancel = np.round(np.clip(5.4 - 0.03 * t + rng.normal(0, 0.5, 24), 2.5, 9), 2)
    online_share = np.round(np.clip(46 + 0.5 * t + rng.normal(0, 1.6, 24), 30, 75), 1)
    df = pd.DataFrame({
        "month": months.strftime("%Y-%m-%d"),
        "orders": orders,
        "revenue_gbp": revenue,
        "avg_order_value_gbp": aov,
        "conversion_rate_pct": conv,
        "cancellation_rate_pct": cancel,
        "online_revenue_share_pct": online_share,
    })
    return df

METRICS = {
    "revenue_gbp": ("Revenue", "gbp"),
    "orders": ("Orders", "int"),
    "avg_order_value_gbp": ("Average order value", "gbp"),
    "conversion_rate_pct": ("Conversion rate", "pct"),
    "cancellation_rate_pct": ("Cancellation rate", "pct"),
    "online_revenue_share_pct": ("Online revenue share", "pct"),
}

def fmt(value, kind):
    if kind == "gbp":
        return f"GBP {value:,.0f}" if abs(value) >= 1000 else f"GBP {value:,.2f}"
    if kind == "pct":
        return f"{value:.2f}%"
    return f"{value:,.0f}"

# ------------------------------------------------------------- fact pack
def build_fact_pack(df, i):
    """Deterministic facts for month i. This is the only source of truth
    the summariser is allowed to use."""
    row, prev = df.iloc[i], df.iloc[i - 1]
    facts = []
    for col, (label, kind) in METRICS.items():
        cur, old = float(row[col]), float(prev[col])
        mom = (cur - old) / old * 100 if old else 0.0
        fact = {
            "id": f"{col}_{row['month'][:7]}",
            "metric": col, "label": label, "kind": kind,
            "value": round(cur, 2), "value_text": fmt(cur, kind),
            "prev_value": round(old, 2), "prev_text": fmt(old, kind),
            "mom_pct": round(mom, 2),
            "mom_text": f"{mom:+.1f}%",
            "direction": "up" if mom > 0.05 else "down" if mom < -0.05 else "flat",
        }
        if i >= 12:
            yoy_old = float(df.iloc[i - 12][col])
            fact["yoy_pct"] = round((cur - yoy_old) / yoy_old * 100, 2)
            fact["yoy_text"] = f"{fact['yoy_pct']:+.1f}%"
        facts.append(fact)
    ranked = sorted(facts, key=lambda f: abs(f["mom_pct"]), reverse=True)
    return {
        "month": row["month"][:7],
        "month_label": pd.Timestamp(row["month"]).strftime("%B %Y"),
        "facts": facts,
        "top_movers": [f["id"] for f in ranked[:3]],
        "allowed_numbers": sorted({round(abs(v), 2) for f in facts
                                   for v in (f["value"], f["prev_value"],
                                             f["mom_pct"], f.get("yoy_pct", 0))}),
    }

# ---------------------------------------------------------------- prompt
SYSTEM_PROMPT = """You are a reporting assistant. Write a short executive
summary using ONLY the facts in the fact pack provided.
Rules:
1. Every number you write must appear in the fact pack, exactly as given.
2. Never explain why a metric moved. No causes, no speculation.
3. Direction words (rose, fell, grew, dropped) must match the direction
   field of that fact.
4. Structure: Headline, What moved, Watch-outs, Next check.
5. Maximum 160 words. If a fact is missing, say it is not available.
A human analyst reviews your draft before it is sent."""

def build_prompt(pack):
    return SYSTEM_PROMPT, "Fact pack:\n" + json.dumps(pack, indent=2)

# ------------------------------------------------------ template summary
DIR_WORD = {"up": "rose", "down": "fell", "flat": "was flat"}
def template_summary(pack):
    by_id = {f["id"]: f for f in pack["facts"]}
    rev = by_id[f"revenue_gbp_{pack['month']}"]
    movers = [by_id[i] for i in pack["top_movers"]]
    lines = [
        f"Headline: {pack['month_label']} revenue was {rev['value_text']}, "
        f"{rev['mom_text']} versus the previous month ({rev['prev_text']}).",
        "What moved: " + "; ".join(
            f"{m['label']} {DIR_WORD[m['direction']]} {m['mom_text']} "
            f"to {m['value_text']}" for m in movers) + ".",
    ]
    cancel = by_id[f"cancellation_rate_pct_{pack['month']}"]
    lines.append(
        f"Watch-outs: Cancellation rate was {cancel['value_text']} "
        f"({cancel['mom_text']} month on month). The fact pack contains "
        f"no cause, so none is stated here.")
    lines.append(
        "Next check: A human analyst should confirm the largest movers "
        "against source data before this summary is shared.")
    return "\n".join(lines)

# -------------------------------------------------------------- validator
CAUSAL_PHRASES = ["because", "due to", "driven by", "thanks to",
                  "caused by", "as a result of", "led to", "boosted by"]
UP_WORDS = ["rose", "grew", "increased", "climbed", "jumped"]
DOWN_WORDS = ["fell", "dropped", "declined", "decreased", "slipped"]
NUM_RE = re.compile(r"\d[\d,]*\.?\d*")

def validate(text, pack):
    """Return list of guardrail failures. Empty list means pass."""
    failures = []
    allowed = set()
    for n in pack["allowed_numbers"]:
        allowed.add(round(n, 2)); allowed.add(round(n, 1)); allowed.add(round(n, 0))
    # years and counts of sections are not metrics
    allowed.update({2025, 2026, 160})
    for raw in NUM_RE.findall(text):
        val = float(raw.replace(",", ""))
        if not any(abs(val - a) < 0.051 for a in allowed):
            failures.append(f"ungrounded_number:{raw}")
    low = text.lower()
    for phrase in CAUSAL_PHRASES:
        if phrase in low:
            failures.append(f"causal_claim:{phrase}")
    for section in ["headline", "what moved", "watch-outs", "next check"]:
        if section not in low:
            failures.append(f"missing_section:{section}")
    if len(text.split()) > 170:
        failures.append("too_long")
    # direction check: metric label near a direction word must agree
    for f in pack["facts"]:
        label = f["label"].lower()
        for m in re.finditer(re.escape(label), low):
            # "online revenue share" contains the word revenue, skip it
            if label == "revenue" and low[m.end():m.end() + 6] == " share":
                continue
            window = re.split(r"[;.]", low[m.start():m.start() + 90])[0]
            if f["direction"] == "down" and any(w in window for w in UP_WORDS):
                failures.append(f"wrong_direction:{f['metric']}")
            if f["direction"] == "up" and any(w in window for w in DOWN_WORDS):
                failures.append(f"wrong_direction:{f['metric']}")
    return sorted(set(failures))

# ------------------------------------------------------------------ main
def main():
    os.makedirs(f"{BASE}/data", exist_ok=True)
    os.makedirs(f"{BASE}/output", exist_ok=True)
    os.makedirs(f"{BASE}/prompts", exist_ok=True)
    df = generate_kpis()
    df.to_csv(f"{BASE}/data/kpi_monthly.csv", index=False)

    packs, summaries, eval_rows = [], {}, []
    for i in range(1, len(df)):          # 23 monthly summaries
        pack = build_fact_pack(df, i)
        text = template_summary(pack)
        failures = validate(text, pack)
        packs.append(pack); summaries[pack["month"]] = text
        covered = sum(1 for mid in pack["top_movers"]
                      if next(f for f in pack["facts"] if f["id"] == mid)["label"] in text)
        eval_rows.append({
            "month": pack["month"], "words": len(text.split()),
            "guardrail_pass": len(failures) == 0,
            "failures": ";".join(failures),
            "top_mover_coverage": covered / 3,
        })
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(f"{BASE}/output/evaluation.csv", index=False)
    with open(f"{BASE}/output/fact_packs.json", "w") as fh:
        json.dump(packs, fh, indent=2)
    with open(f"{BASE}/output/summaries.md", "w") as fh:
        for month, text in summaries.items():
            fh.write(f"## {month}\n\n{text}\n\n")
    system, user = build_prompt(packs[-1])
    with open(f"{BASE}/prompts/example_prompt.txt", "w") as fh:
        fh.write("SYSTEM:\n" + system + "\n\nUSER:\n" + user + "\n")

    # Adversarial tests: corrupt clean summaries in known ways and check
    # the validator catches each one. This is the real guardrail test.
    tests = []
    for pack in packs:
        clean = template_summary(pack)
        rev = next(f for f in pack["facts"] if f["metric"] == "revenue_gbp")
        corrupted = {
            "invented_number": clean.replace(rev["value_text"], "GBP 999,999"),
            "invented_cause": clean + " Revenue moved because of a marketing campaign.",
            "missing_section": clean.split("Watch-outs:")[0],
            "clean_control": clean,
        }
        # wrong direction: flip the first mover direction word if present
        flipped = clean
        for up, down in zip(UP_WORDS, DOWN_WORDS):
            if f" {up} " in flipped:
                flipped = flipped.replace(f" {up} ", f" {down} ", 1); break
            if f" {down} " in flipped:
                flipped = flipped.replace(f" {down} ", f" {up} ", 1); break
        corrupted["wrong_direction"] = flipped
        for name, text in corrupted.items():
            failures = validate(text, pack)
            expected_pass = name == "clean_control"
            tests.append({
                "month": pack["month"], "test": name,
                "validator_passed": len(failures) == 0,
                "expected_pass": expected_pass,
                "correct": (len(failures) == 0) == expected_pass,
                "failures": ";".join(failures),
            })
    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(f"{BASE}/output/guardrail_tests.csv", index=False)

    by_test = tests_df.groupby("test")["correct"].agg(["sum", "count", "mean"])
    summary = {
        "months_of_kpi_data": int(len(df)),
        "summaries_generated": int(len(eval_df)),
        "clean_summaries_passing_guardrails": int(eval_df["guardrail_pass"].sum()),
        "mean_top_mover_coverage_pct": round(float(eval_df["top_mover_coverage"].mean() * 100), 1),
        "mean_summary_words": round(float(eval_df["words"].mean()), 1),
        "adversarial_tests_total": int(len(tests_df)),
        "adversarial_tests_correct": int(tests_df["correct"].sum()),
        "adversarial_accuracy_pct": round(float(tests_df["correct"].mean() * 100), 1),
        "detection_by_test": {k: f"{int(r['sum'])}/{int(r['count'])}"
                              for k, r in by_test.iterrows()},
        "latest_month": packs[-1]["month_label"],
        "latest_summary": summaries[packs[-1]["month"]],
        "mode": "template (deterministic, no live LLM API call claimed)",
        "seed": SEED,
    }
    with open(f"{BASE}/output/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---------------------------------------------------------- charts
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13,
                         "axes.titleweight": "bold"})
    # 1. guardrail detection by test type
    order = ["clean_control", "invented_number", "invented_cause",
             "wrong_direction", "missing_section"]
    labels = ["Clean summary\n(should pass)", "Invented\nnumber",
              "Invented\ncause", "Wrong\ndirection", "Missing\nsection"]
    vals = [by_test.loc[o, "mean"] * 100 for o in order]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, vals, color=["#2e7d6b"] + ["#2456a6"] * 4)
    for b, o in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                f"{int(by_test.loc[o,'sum'])}/{int(by_test.loc[o,'count'])}",
                ha="center", fontweight="bold")
    ax.set_ylim(0, 112); ax.set_ylabel("Validator decision correct (%)")
    ax.set_title("Guardrail validator: clean drafts pass, corrupted drafts are caught")
    fig.tight_layout(); fig.savefig(f"{BASE}/output/linkedin-guardrail-tests.png", dpi=200)
    plt.close(fig)

    # 2. revenue and orders, the KPIs being summarised
    months = pd.to_datetime(df["month"])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(months, df["revenue_gbp"] / 1000, marker="o", color="#2456a6",
            label="Revenue (GBP thousands)")
    ax2 = ax.twinx()
    ax2.plot(months, df["orders"], marker="s", color="#e08a2e", label="Orders")
    ax.set_title("Synthetic monthly KPIs fed into the fact pack (Jan 2025 to Dec 2026)")
    ax.set_ylabel("Revenue (GBP thousands)"); ax2.set_ylabel("Orders")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
    fig.autofmt_xdate(rotation=30); fig.tight_layout()
    fig.savefig(f"{BASE}/output/linkedin-kpi-input.png", dpi=200); plt.close(fig)

    # 3. pipeline stages as a simple flow chart
    fig, ax = plt.subplots(figsize=(9, 3.2)); ax.axis("off")
    stages = ["1. KPI table\n(SQL / Python)", "2. Fact pack\n(checked numbers)",
              "3. Summariser\n(template or LLM)", "4. Validator\n(guardrails)",
              "5. Human review\n(analyst sign-off)"]
    for idx, stage in enumerate(stages):
        ax.add_patch(plt.Rectangle((idx * 2, 0.3), 1.8, 1.1,
                                   facecolor="#eef3fb", edgecolor="#2456a6", lw=1.6))
        ax.text(idx * 2 + 0.9, 0.85, stage, ha="center", va="center", fontsize=10)
        if idx < 4:
            ax.annotate("", xy=(idx * 2 + 2.0, 0.85), xytext=(idx * 2 + 1.82, 0.85),
                        arrowprops=dict(arrowstyle="->", color="#2456a6", lw=1.8))
    ax.set_xlim(-0.1, 10); ax.set_ylim(0, 1.7)
    ax.set_title("Pipeline: the model only ever sees checked facts, never raw tables")
    fig.tight_layout(); fig.savefig(f"{BASE}/output/linkedin-pipeline.png", dpi=200)
    plt.close(fig)

    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
