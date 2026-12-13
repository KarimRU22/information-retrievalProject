"""Step 5: performance analysis required by the course brief (section 4).

This calls the SAME pipeline functions the agents' tools call (preprocess.py,
algorithms.py) directly, so many settings can be swept quickly and
deterministically, without dozens of slow LLM-orchestrated runs. The LLM cost
per agent (calls, time) comes from results/llm_log.jsonl of a real agent run.

  1. runtime of every task-agent step and every algorithm at 10/50/100% of the data
  2. effect of min_support (itemsets, rules, runtime)
  3. effect of outlier removal (runtime, memory, itemsets, rules, hold-out quality)
  4. track-level reference run
  5. statistical significance of the runtime differences (5 repeated runs,
     paired t-tests) -- rule quality significance is in each hold-out check

Output: results/experiments.json  (charts: src/plots.py, GUI Screen 3, report)
Run:    python src/experiments.py
"""
import json
import statistics
import sys
import time
from itertools import combinations
from pathlib import Path

from scipy.stats import ttest_rel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import preprocess
import algorithms

LEVEL = "artist"
MIN_SUPPORT, MIN_CONF, MIN_LIFT = 0.05, 0.3, 1.0
SUPPORT_SWEEP = [0.02, 0.03, 0.05, 0.08, 0.1]
SIZE_FRACTIONS = [0.1, 0.5, 1.0]
REPEATS = 5
SAMPLE = config.SAMPLE_DIR / "playlists.jsonl"
SUBSET = config.ROOT / "data" / "processed" / "exp_subset.jsonl"


def mine_all(tx, min_support, test_tx=None):
    """Run the three algorithms (+ rules, + hold-out check if test_tx is given)."""
    out = {}
    for algo in algorithms.ALGORITHMS:
        freq, stats = algorithms.mine(tx, algo, min_support)
        rules = algorithms.make_rules(freq, len(tx), MIN_CONF, MIN_LIFT)
        stats["rules_found"] = len(rules)
        if test_tx is not None:
            stats["holdout"], _ = algorithms.evaluate_rules(rules, test_tx)
        out[algo] = stats
    return out


def prepare(df, level, remove=True):
    """Filtered table -> (train, test) transactions, like Agents 2-4."""
    train_pids, test_pids = preprocess.split_playlists(df)
    train, _ = preprocess.build_transactions(df[df["pid"].isin(train_pids)], level)
    test, _ = preprocess.build_transactions(df[df["pid"].isin(test_pids)], level)
    if not remove:
        return train, test
    clean, _ = preprocess.remove_outliers(train)
    vocab = {i for t in clean for i in t}
    test = [x for x in ([i for i in t if i in vocab] for t in test) if len(x) >= 2]
    return clean, test


def stage_times(n_lines):
    """Time each task agent's computation (its tool) on the first n playlists."""
    with SAMPLE.open(encoding="utf-8") as src, SUBSET.open("w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i >= n_lines:
                break
            dst.write(line)
    t = {}
    s = time.perf_counter(); df, _ = preprocess.transform(SUBSET); t["1_transformation"] = time.perf_counter() - s
    s = time.perf_counter(); df, _ = preprocess.filter_records(df)
    train_pids, test_pids = preprocess.split_playlists(df); t["2_filtering"] = time.perf_counter() - s
    s = time.perf_counter()
    train, _ = preprocess.build_transactions(df[df["pid"].isin(train_pids)], LEVEL)
    test, _ = preprocess.build_transactions(df[df["pid"].isin(test_pids)], LEVEL)
    t["3_feature_extraction"] = time.perf_counter() - s
    s = time.perf_counter(); clean, _ = preprocess.remove_outliers(train)
    vocab = {i for x in clean for i in x}
    test = [x for x in ([i for i in y if i in vocab] for y in test) if len(x) >= 2]
    t["4_outlier_detection"] = time.perf_counter() - s
    s = time.perf_counter(); per_algo, rules = {}, {}
    for algo in algorithms.ALGORITHMS:
        freq, per_algo[algo] = algorithms.mine(clean, algo, MIN_SUPPORT)
        rules[algo] = algorithms.make_rules(freq, len(clean), MIN_CONF, MIN_LIFT)
    t["5_algorithm_execution"] = time.perf_counter() - s
    s = time.perf_counter()
    for algo in algorithms.ALGORITHMS:
        algorithms.evaluate_rules(rules[algo], test)
    t["6_evaluation"] = time.perf_counter() - s
    SUBSET.unlink()
    return {"playlists": n_lines, "train_transactions": len(clean),
            "agent_step_runtime_s": {k: round(v, 3) for k, v in t.items()},
            "per_algorithm": per_algo}


def run():
    if not SAMPLE.exists():
        sys.exit("No sample found -- run sample_data.py (or the workflow) first.")
    n_total = sum(1 for _ in SAMPLE.open(encoding="utf-8"))
    results = {"level": LEVEL, "min_support": MIN_SUPPORT, "min_confidence": MIN_CONF,
               "min_lift": MIN_LIFT, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # 1. every agent step and every algorithm at 10 / 50 / 100 %
    results["runtime_vs_size"] = {}
    for frac in SIZE_FRACTIONS:
        results["runtime_vs_size"][f"{int(frac * 100)}%"] = stage_times(int(n_total * frac))
        print(f"[size] {int(frac * 100)}% done")

    df, _ = preprocess.transform(SAMPLE)
    df, _ = preprocess.filter_records(df)
    clean, test_clean = prepare(df, LEVEL)
    raw, test_raw = prepare(df, LEVEL, remove=False)

    # 2. effect of min_support
    results["effect_of_min_support"] = {str(ms): mine_all(clean, ms) for ms in SUPPORT_SWEEP}
    print("[support] done")

    # 3. effect of outlier removal (with hold-out quality)
    results["effect_of_outlier_removal"] = {
        "without_outlier_removal": {"playlists": len(raw), "per_algorithm": mine_all(raw, MIN_SUPPORT, test_raw)},
        "with_outlier_removal": {"playlists": len(clean), "per_algorithm": mine_all(clean, MIN_SUPPORT, test_clean)},
    }
    print("[outliers] done")

    # 4. track level, once, for reference
    track, _ = prepare(df, "track")
    results["track_level_reference"] = {"playlists": len(track), "min_support": 0.01,
                                        "per_algorithm": mine_all(track, 0.01)}
    print("[track] done")

    # 5. significance: repeat the main setting, paired t-test on runtimes
    runs = {a: [] for a in algorithms.ALGORITHMS}
    for _ in range(REPEATS):
        for a in algorithms.ALGORITHMS:
            runs[a].append(algorithms.mine(clean, a, MIN_SUPPORT)[1]["runtime_s"])
    tests = {}
    for a, b in combinations(algorithms.ALGORITHMS, 2):
        stat = ttest_rel(runs[a], runs[b])
        tests[f"{a} vs {b}"] = {"t": round(float(stat.statistic), 2), "p_value": float(f"{stat.pvalue:.3g}"),
                                "significant_p_lt_0.05": bool(stat.pvalue < 0.05)}
    results["significance"] = {
        "repeats": REPEATS,
        "runtime_mean_std_s": {a: [round(statistics.mean(v), 3), round(statistics.stdev(v), 3)]
                               for a, v in runs.items()},
        "runtimes_s": runs, "paired_t_tests": tests}
    print("[significance] done")

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "experiments.json").write_text(json.dumps(results, indent=2, default=str))
    print("Saved results/experiments.json")
    return results


if __name__ == "__main__":
    run()
