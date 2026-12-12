"""Agent-facing tools (smolagents @tool functions).

Each tool is a thin wrapper around the already-tested pipeline functions in
sample_data.py / preprocess.py / algorithms.py. A tool:
  - does all the real computation itself (the LLM never computes a number),
  - reads/writes the shared workspace on disk (data/processed, results/),
  - returns ONLY a small JSON-safe summary dict -- never raw rows/transactions.

A simple playlist-level train/test hold-out (85/15) is introduced here so
Agent 6 (Evaluation) has unseen data to check rules against, per the brief's
"use the test (hold-out) part where applicable".
"""
import json
import pickle
import random
import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd
from smolagents import tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import preprocess
import sample_data
import algorithms

PROCESSED_DIR = config.ROOT / "data" / "processed"
RESULTS_DIR = config.RESULTS_DIR
TEST_FRACTION = 0.15
SPLIT_SEED = 42


def _save(obj, name: str):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / name, "wb") as fh:
        pickle.dump(obj, fh)


def _load(name: str):
    with open(PROCESSED_DIR / name, "rb") as fh:
        return pickle.load(fh)


def _save_json(obj, name: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / name).write_text(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------- Agent 1
@tool
def tool_sample_and_transform(n_playlists: int = 20000) -> dict:
    """Load raw MPD slices, sample N playlists, and flatten them into one table.

    Combines step-1 sampling (sample_data.py) with step-2 transformation
    (preprocess.transform) so Agent 1 has a single entry point. Saves the
    flat table to data/processed/transformed.pkl.

    Args:
        n_playlists: how many playlists to sample from the raw MPD slices.

    Returns:
        Summary dict with row/playlist/track/artist counts before any filtering.
    """
    out_path = config.SAMPLE_DIR / "playlists.jsonl"
    cached_count = 0
    if out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            cached_count = sum(1 for _ in fh)
    if cached_count != n_playlists:
        slices = sample_data.pick_slices(config.RAW_DIR, n_playlists, config.SEED)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with out_path.open("w", encoding="utf-8") as out:
            for f in slices:
                data = json.loads(f.read_text(encoding="utf-8"))
                for p in data["playlists"]:
                    if written >= n_playlists:
                        break
                    row = {k: p.get(k) for k in sample_data.KEEP_PLAYLIST}
                    row["tracks"] = [{k: t.get(k) for k in sample_data.KEEP_TRACK} for t in p.get("tracks", [])]
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1

    df, summary = preprocess.transform(out_path)
    _save(df, "transformed.pkl")
    summary["n_playlists_requested"] = n_playlists
    _save_json(summary, "agent1_transform_report.json")
    return summary


# ---------------------------------------------------------------- Agent 2
@tool
def tool_filter_and_split(test_fraction: float = TEST_FRACTION) -> dict:
    """Remove invalid/duplicate rows, then split playlists into train/hold-out.

    Reads data/processed/transformed.pkl. Saves filtered.pkl, track_lookup.pkl,
    train_pids.pkl and test_pids.pkl (the hold-out set, never used for mining,
    only for Agent 6's evaluation).

    Args:
        test_fraction: fraction of playlists set aside as the hold-out test set.

    Returns:
        Summary dict: rows before/after, duplicates removed, train/test playlist counts.
    """
    df = _load("transformed.pkl")
    df, summary = preprocess.filter_records(df)
    _save(df[["pid", "track_uri", "track_name", "artist_uri", "artist_name"]]
          .drop_duplicates(["track_uri"]).set_index("track_uri"), "track_lookup.pkl")

    pids = sorted(df["pid"].unique().tolist())
    rng = random.Random(SPLIT_SEED)
    rng.shuffle(pids)
    n_test = max(1, int(len(pids) * test_fraction))
    test_pids, train_pids = set(pids[:n_test]), set(pids[n_test:])
    _save(df, "filtered.pkl")
    _save(train_pids, "train_pids.pkl")
    _save(test_pids, "test_pids.pkl")

    summary["train_playlists"] = len(train_pids)
    summary["test_playlists"] = len(test_pids)
    summary["test_fraction"] = test_fraction
    _save_json(summary, "agent2_filter_report.json")
    return summary


# ---------------------------------------------------------------- Agent 3
@tool
def tool_build_transactions(level: str = "artist") -> dict:
    """Build one transaction (set of items) per playlist, for train and test splits.

    level='track' -> items are track URIs (dense, sparse data). level='artist'
    -> items are artist URIs (denser, fewer unique items). Reads filtered.pkl
    and the train/test playlist-id split from Agent 2. Saves
    tx_{level}_raw_train.pkl and tx_{level}_raw_test.pkl.

    Args:
        level: granularity of an item, either "track" or "artist".

    Returns:
        Summary dict with transaction counts and item statistics for train/test.
    """
    df = _load("filtered.pkl")
    train_pids, test_pids = _load("train_pids.pkl"), _load("test_pids.pkl")

    train_tx, train_summary = preprocess.build_transactions(df[df["pid"].isin(train_pids)], level)
    test_tx, test_summary = preprocess.build_transactions(df[df["pid"].isin(test_pids)], level)
    _save(train_tx, f"tx_{level}_raw_train.pkl")
    _save(test_tx, f"tx_{level}_raw_test.pkl")

    summary = {"level": level, "train": train_summary, "test": test_summary}
    _save_json(summary, f"agent3_transactions_{level}_report.json")
    return summary


# ---------------------------------------------------------------- Agent 4
@tool
def tool_remove_outliers(level: str = "artist", iqr_k: float = 1.5, min_item_count: int = 5) -> dict:
    """Detect and remove outlier playlists and extremely rare items (train set only).

    Playlist-length outliers are detected with the IQR rule; items appearing
    in fewer than min_item_count playlists are dropped (they can never reach
    typical minimum-support thresholds). The test set is restricted to the
    same item vocabulary learned from train (so mining never sees items it
    could not have learned) but is NOT itself outlier-trimmed, to stay a
    realistic, unseen hold-out sample. Saves tx_{level}_clean_train.pkl and
    tx_{level}_eval_test.pkl.

    Args:
        level: granularity of an item, either "track" or "artist".
        iqr_k: IQR multiplier for the playlist-length outlier bounds.
        min_item_count: minimum number of playlists an item must appear in.

    Returns:
        Summary dict: bounds used, outliers removed, rare items removed, items kept.
    """
    train_tx = _load(f"tx_{level}_raw_train.pkl")
    test_tx = _load(f"tx_{level}_raw_test.pkl")

    clean_train, summary = preprocess.remove_outliers(train_tx, iqr_k, min_item_count)
    vocab = {i for t in clean_train for i in t}
    eval_test = [[i for i in t if i in vocab] for t in test_tx]
    eval_test = [t for t in eval_test if len(t) >= 2]

    _save(clean_train, f"tx_{level}_clean_train.pkl")
    _save(eval_test, f"tx_{level}_eval_test.pkl")
    summary["test_playlists_before"] = len(test_tx)
    summary["test_playlists_after_vocab_restriction"] = len(eval_test)
    _save_json(summary, f"agent4_outliers_{level}_report.json")
    return summary


# ---------------------------------------------------------------- Agent 5
@tool
def tool_run_algorithms(level: str = "artist", min_support: float = 0.05,
                         min_confidence: float = 0.3, min_lift: float = 1.0) -> dict:
    """Run Apriori, FP-Growth and Eclat on the same (cleaned, training) transactions.

    Reads tx_{level}_clean_train.pkl. Saves frequent itemsets and rules per
    algorithm under results/. The three algorithms are run under identical
    conditions so their runtime/memory/output can be compared directly.

    Args:
        level: granularity of an item, either "track" or "artist".
        min_support: minimum support threshold passed to all three algorithms.
        min_confidence: minimum confidence threshold for rule generation.
        min_lift: minimum lift threshold for rule generation.

    Returns:
        Summary dict: per-algorithm runtime/memory/itemset counts, whether all
        three agree on the same itemsets, and the rule count per algorithm.
    """
    tx = _load(f"tx_{level}_clean_train.pkl")
    per_algo, freqs = {}, {}
    for algo in algorithms.ALGORITHMS:
        freq, stats = algorithms.mine(tx, algo, min_support)
        freqs[algo] = freq
        rules = algorithms.make_rules(freq, len(tx), min_confidence, min_lift)
        _save(freq, f"{level}_freq_{algo}.pkl")
        _save(rules, f"{level}_rules_{algo}.pkl")
        stats["rules_found"] = len(rules)
        per_algo[algo] = stats

    agree = (algorithms.same_result(freqs["apriori"], freqs["fpgrowth"])
             and algorithms.same_result(freqs["apriori"], freqs["eclat"]))
    summary = {"level": level, "min_support": min_support, "min_confidence": min_confidence,
               "min_lift": min_lift, "per_algorithm": per_algo, "same_itemsets_all_three": agree}
    _save_json(summary, f"agent5_algorithms_{level}_report.json")
    return summary


# ---------------------------------------------------------------- Agent 6
@tool
def tool_evaluate(level: str = "artist", top_n: int = 10) -> dict:
    """Evaluate and compare the three algorithms' rules on the hold-out test set.

    Reads the rules saved by Agent 5 and tx_{level}_eval_test.pkl (unseen
    playlists). For each algorithm's top rules by lift, computes the
    "validation rate": the fraction of hold-out playlists that contain the
    antecedent and also contain the consequent (i.e. whether the rule's
    pattern actually holds on unseen data).

    Args:
        level: granularity of an item, either "track" or "artist".
        top_n: how many top-by-lift rules per algorithm to validate.

    Returns:
        Summary dict with per-algorithm rule counts, top rules, and their
        hold-out validation rates.
    """
    test_tx = [set(t) for t in _load(f"tx_{level}_eval_test.pkl")]
    result = {}
    for algo in algorithms.ALGORITHMS:
        rules = _load(f"{level}_rules_{algo}.pkl")
        top = rules.sort_values("lift", ascending=False).head(top_n)
        validated = []
        for _, r in top.iterrows():
            antecedent, consequent = set(r["antecedents"]), set(r["consequents"])
            covering = [t for t in test_tx if antecedent <= t]
            hit = [t for t in covering if consequent <= t]
            rate = len(hit) / len(covering) if covering else None
            validated.append({
                "antecedents": sorted(antecedent), "consequents": sorted(consequent),
                "train_confidence": float(r["confidence"]), "train_lift": float(r["lift"]),
                "holdout_playlists_matching_antecedent": len(covering),
                "holdout_validation_rate": rate,
            })
        result[algo] = {"total_rules": len(rules), "top_rules_validated": validated}

    summary = {"level": level, "test_playlists": len(test_tx), "per_algorithm": result}
    _save_json(summary, f"agent6_evaluation_{level}_report.json")
    return summary
