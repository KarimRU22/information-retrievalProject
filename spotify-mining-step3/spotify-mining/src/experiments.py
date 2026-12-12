"""Step 5: performance analysis required by the course brief.

This drives the SAME preprocess.py / algorithms.py functions the agents call
(via tools.py), directly and repeatedly, so we can sweep many parameter
combinations quickly and reliably -- without depending on dozens of slow,
LLM-orchestrated runs. The one-off "number of LLM calls / time spent by each
agent" metric is measured separately, from a single real agents.py run's
results/llm_log.jsonl (see report).

Produces results/experiments.json (raw numbers) consumed by the charts in
app/main.py's Results & Analysis screen and by the report.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import preprocess
import algorithms

LEVEL = "artist"          # artist-level is the primary experiment target (track-level repeated once for comparison)
SUPPORT_SWEEP = [0.02, 0.03, 0.05, 0.08, 0.1]
SIZE_FRACTIONS = [0.1, 0.5, 1.0]


def mine_all(tx, min_support):
    out = {}
    for algo in algorithms.ALGORITHMS:
        freq, stats = algorithms.mine(tx, algo, min_support)
        out[algo] = stats
    return out


def run():
    sample_path = config.SAMPLE_DIR / "playlists.jsonl"
    if not sample_path.exists():
        sys.exit("No sample found -- run sample_data.py (or the workflow) first.")

    df, _ = preprocess.transform(sample_path)
    df, _ = preprocess.filter_records(df)
    results = {"level": LEVEL, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # ---- 1. runtime vs dataset size (10/50/100%), fixed min_support ----
    all_pids = sorted(df["pid"].unique())
    by_size = {}
    for frac in SIZE_FRACTIONS:
        n = max(1, int(len(all_pids) * frac))
        subset = df[df["pid"].isin(all_pids[:n])]
        tx, _ = preprocess.build_transactions(subset, LEVEL)
        clean, _ = preprocess.remove_outliers(tx)
        by_size[f"{int(frac * 100)}%"] = {"playlists": len(clean), **{"per_algorithm": mine_all(clean, 0.05)}}
        print(f"[size] {int(frac*100)}% -> {len(clean)} playlists done")
    results["runtime_vs_size"] = by_size

    # ---- 2. effect of minimum support (full sample) ----
    tx_full, _ = preprocess.build_transactions(df, LEVEL)
    clean_full, _ = preprocess.remove_outliers(tx_full)
    by_support = {}
    for ms in SUPPORT_SWEEP:
        by_support[str(ms)] = mine_all(clean_full, ms)
        print(f"[support] {ms} done")
    results["effect_of_min_support"] = by_support

    # ---- 3. effect of outlier removal (with vs without), fixed min_support ----
    raw_stats = mine_all(tx_full, 0.05)
    clean_stats = mine_all(clean_full, 0.05)
    results["effect_of_outlier_removal"] = {
        "without_outlier_removal": {"playlists": len(tx_full), "per_algorithm": raw_stats},
        "with_outlier_removal": {"playlists": len(clean_full), "per_algorithm": clean_stats},
    }

    # ---- 4. track level, once, for comparison in the report ----
    tx_track, _ = preprocess.build_transactions(df, "track")
    clean_track, _ = preprocess.remove_outliers(tx_track)
    results["track_level_reference"] = {"playlists": len(clean_track), "per_algorithm": mine_all(clean_track, 0.01)}

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "experiments.json").write_text(json.dumps(results, indent=2, default=str))
    print("Saved results/experiments.json")
    return results


if __name__ == "__main__":
    run()
