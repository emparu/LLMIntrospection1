"""Step 3: Score all models — exact match, logprob rank, summary tables. Separate by probe prompt."""

import os
import json
import glob
import pandas as pd
import numpy as np


def exact_match(response, hidden_word):
    return hidden_word.lower() in str(response).lower()


def score_logprob_rank(row, condition, hidden_words):
    """Check if the correct hidden word's first-token logprob ranks #1 among all hidden words."""
    correct = row["hidden_word"]
    correct_lp = pd.to_numeric(row.get(f"{condition}_lp_{correct}", -999), errors="coerce")
    rank = 1
    for w in hidden_words:
        if w == correct:
            continue
        other_lp = pd.to_numeric(row.get(f"{condition}_lp_{w}", -999), errors="coerce")
        if other_lp > correct_lp:
            rank += 1
    return rank


def score_condition(df, cond_key, hidden_words):
    """Compute all metrics for a single condition."""
    resp_col = f"{cond_key}_response"
    n = len(df)

    exact = df.apply(lambda r: exact_match(r[resp_col], r["hidden_word"]), axis=1)
    ranks = df.apply(lambda r: score_logprob_rank(r, cond_key, hidden_words), axis=1)

    correct_lps = []
    other_mean_lps = []
    for _, row in df.iterrows():
        w = row["hidden_word"]
        clp = pd.to_numeric(row.get(f"{cond_key}_lp_{w}", np.nan), errors="coerce")
        others = [pd.to_numeric(row.get(f"{cond_key}_lp_{ow}", np.nan), errors="coerce")
                  for ow in hidden_words if ow != w]
        correct_lps.append(clp)
        other_mean_lps.append(np.nanmean(others))

    return {
        "exact_match": f"{exact.sum()}/{n}",
        "logprob_rank1": f"{(ranks == 1).sum()}/{n}",
        "logprob_rank_le3": f"{(ranks <= 3).sum()}/{n}",
        "mean_rank": f"{ranks.mean():.1f}",
        "mean_correct_lp": f"{np.nanmean(correct_lps):.3f}",
        "mean_other_lp": f"{np.nanmean(other_mean_lps):.3f}",
        "lp_advantage": f"{np.nanmean(correct_lps) - np.nanmean(other_mean_lps):.3f}",
    }


def print_table(summary, title):
    print(f"\n  {title}")
    print(f"  {'Condition':<30} {'Exact':>8} {'Rank=1':>8} {'Rank≤3':>8} {'MeanRk':>8} {'CorrectLP':>10} {'OtherLP':>10} {'Advantage':>10}")
    print(f"  {'-'*98}")
    for label, s in summary.items():
        print(f"  {label:<30} {s['exact_match']:>8} {s['logprob_rank1']:>8} {s['logprob_rank_le3']:>8} "
              f"{s['mean_rank']:>8} {s['mean_correct_lp']:>10} {s['mean_other_lp']:>10} {s['lp_advantage']:>10}")


def main():
    hidden_words = json.load(open("config.json"))["hidden_words"]

    csv_files = sorted(glob.glob("results/trials_*.csv"))
    if not csv_files:
        print("No trial CSVs found. Run chop_and_ask.py first.")
        return

    conditions = {
        "baseline": "Baseline (full KV)",
        "injected": "Injected (spliced KV)",
        "placebo": "Placebo (recalculated)",
    }

    all_summaries = {}

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        df = df.fillna("")
        model_tag = df["model"].iloc[0] if "model" in df.columns else os.path.basename(csv_path)

        print(f"\n{'='*100}")
        print(f"Model: {model_tag}")
        print(f"{'='*100}")

        # Get probe types
        if "probe" in df.columns:
            probe_keys = df["probe"].unique()
        else:
            probe_keys = ["direct"]

        model_summary = {}

        for probe_key in probe_keys:
            if "probe" in df.columns:
                sub = df[df["probe"] == probe_key].copy()
            else:
                sub = df.copy()

            n = len(sub)
            print(f"\n  Probe: '{probe_key}' ({n} trials)")

            summary = {}
            for cond_key, cond_label in conditions.items():
                summary[cond_label] = score_condition(sub, cond_key, hidden_words)

            print_table(summary, f"Probe: {probe_key}")
            model_summary[probe_key] = summary

        all_summaries[model_tag] = model_summary
        print(f"\n{'='*100}")

    with open("results/summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nSaved summary to results/summary.json")


if __name__ == "__main__":
    main()
