"""Tools that the task agents call (smolagents @tool functions).

The tools do the real work by calling the functions in sample_data.py,
preprocess.py and algorithms.py. They save the data to data/processed/ and
results/ and only return a small summary dict, so the LLM never sees the
data and never has to calculate a number itself.

Files passed between the agents (data/processed/):
  Agent 1 -> transformed.pkl
  Agent 2 -> filtered.pkl, train_pids.pkl, test_pids.pkl
  Agent 3 -> tx_{level}_raw_{train,test}.pkl and the working copies
             tx_{level}_train.pkl / tx_{level}_test.pkl
  Agent 4 -> overwrites tx_{level}_train/test.pkl, but only after the user
             approved it (OUTLIERS["approved"])
  Agent 5 -> {level}_freq_{algo}.pkl, {level}_rules_{algo}.pkl
  Agent 6 -> results/agent6_evaluation_{level}_report.json

The 7B model sometimes changes our parameters or skips steps, so the tools
always use the user's values (PARAMS) and refuse to run before the steps
they need (DONE). The agent then gets an error message telling it what to do.
"""
import json
import pickle
import sys
import time
from pathlib import Path

from smolagents import tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import preprocess
import sample_data
import algorithms

PROCESSED_DIR = config.ROOT / "data" / "processed"
RESULTS_DIR = config.RESULTS_DIR

# ---- workflow state (guards that keep the LLM on the rails) ----
# The user's parameters. Set from the GUI form / CLI before a run; the main agent
# can change them only through its set_parameters tool (for follow-up requests).
PARAMS = {"n_playlists": config.N_PLAYLISTS, "level": "artist",
          "min_support": 0.05, "min_confidence": 0.3, "min_lift": 1.0}
STEPS = ["transformation", "filtering", "feature_extraction", "outlier_detection",
         "algorithm_execution", "evaluation"]
DONE = set()  # steps finished for the current PARAMS
ALLOW_REDO = {"value": False}  # True in follow-up requests (user may ask to rerun steps)
# Outlier removal permanently changes the mining data: it needs the user's answer,
# given through the main agent's ask_user_approval tool (agents.py).
OUTLIERS = {"detected": False, "approved": None}


def _check(step: str):
    """Return an error message if an earlier step is missing, else start the step."""
    i = STEPS.index(step)
    if step in DONE and not ALLOW_REDO["value"]:
        nxt = [s for s in STEPS if s not in DONE]
        return f"{step} is already done in this run. The next step is: {nxt[0] if nxt else 'none, all done'}."
    missing = [s for s in STEPS[:i] if s not in DONE]
    if missing:
        return (f"Cannot run {step} yet: these steps must run first: {missing}. "
                "Nothing was changed.")
    DONE.intersection_update(STEPS[:i])  # redoing a step invalidates the later ones
    if i <= STEPS.index("outlier_detection"):
        OUTLIERS.update(detected=False, approved=None)
    return None


def record_outlier_decision(approved: bool):
    """Called by ask_user_approval(action='remove_outliers')."""
    OUTLIERS["approved"] = approved
    if not approved and OUTLIERS["detected"]:
        DONE.add("outlier_detection")  # user kept the data as it is


def set_params(**changes) -> dict:
    """Change parameters and forget the steps that depend on them."""
    first = {"n_playlists": "transformation", "level": "feature_extraction",
             "min_support": "algorithm_execution", "min_confidence": "algorithm_execution",
             "min_lift": "algorithm_execution"}
    changed = {k: v for k, v in changes.items() if v is not None and PARAMS.get(k) != v}
    PARAMS.update(changed)
    if changed:
        i = min(STEPS.index(first[k]) for k in changed)
        DONE.intersection_update(STEPS[:i])
    return {"parameters": dict(PARAMS), "changed": list(changed),
            "steps_to_run_now": [s for s in STEPS if s not in DONE]}


def _save(obj, name: str):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / name, "wb") as fh:
        pickle.dump(obj, fh)


def _load(name: str):
    path = PROCESSED_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{name} does not exist yet -- run the previous task agent first.")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _save_json(obj, name: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / name).write_text(json.dumps(obj, indent=2, default=str))


def _timed(summary: dict, t0: float) -> dict:
    summary["tool_runtime_s"] = round(time.perf_counter() - t0, 3)
    summary["user_parameters_used"] = dict(PARAMS)
    return summary


# ---------------------------------------------------------------- Agent 1
@tool
def tool_sample_and_transform(n_playlists: int = None) -> dict:
    """Load the raw MPD slices, sample the requested number of playlists, and convert them into one clean, uniform table.

    The sample size comes from the user's parameters. Saves the table to
    data/processed/transformed.pkl.

    Args:
        n_playlists: sample size.
        Note: optional; the tool always uses the user's parameters.

    Returns:
        Summary dict: number of records and features before and after the
        transformation, missing values, playlist/track/artist counts.
    """
    if err := _check("transformation"):
        return {"error": err}
    t0 = time.perf_counter()
    n_playlists = PARAMS["n_playlists"]
    out_path = config.SAMPLE_DIR / "playlists.jsonl"
    cached = 0
    if out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            cached = sum(1 for _ in fh)
    if cached != n_playlists:  # (re)sample only when the size changed
        slices = sample_data.pick_slices(config.RAW_DIR, n_playlists, config.SEED)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with out_path.open("w", encoding="utf-8") as out:
            for f in slices:
                for p in json.loads(f.read_text(encoding="utf-8"))["playlists"]:
                    if written >= n_playlists:
                        break
                    row = {k: p.get(k) for k in sample_data.KEEP_PLAYLIST}
                    row["tracks"] = [{k: t.get(k) for k in sample_data.KEEP_TRACK} for t in p.get("tracks", [])]
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1

    df, summary = preprocess.transform(out_path)
    _save(df, "transformed.pkl")
    summary["n_playlists_requested"] = n_playlists
    summary = _timed(summary, t0)
    _save_json(summary, "agent1_transform_report.json")
    DONE.add("transformation")
    return summary


# ---------------------------------------------------------------- Agent 2
@tool
def tool_filter_and_split() -> dict:
    """Remove invalid, duplicate and irrelevant records, then set aside a hold-out test set of playlists.

    Reads transformed.pkl. Saves filtered.pkl, train_pids.pkl and test_pids.pkl
    (the hold-out playlists are never mined, only used by Agent 6). The test
    fraction is config.TEST_FRACTION.

    Returns:
        Summary dict: rows before/after, records removed per reason, train/test sizes.
    """
    if err := _check("filtering"):
        return {"error": err}
    t0 = time.perf_counter()
    df, summary = preprocess.filter_records(_load("transformed.pkl"))
    test_fraction = config.TEST_FRACTION
    train_pids, test_pids = preprocess.split_playlists(df, test_fraction)
    _save(df, "filtered.pkl")
    # URI -> readable name, so the GUI can show rules as "Drake => Future"
    names = dict(zip(df["track_uri"], df["track_name"]))
    names.update(zip(df["artist_uri"], df["artist_name"]))
    _save(names, "names.pkl")
    _save(train_pids, "train_pids.pkl")
    _save(test_pids, "test_pids.pkl")
    summary.update({"train_playlists": len(train_pids), "test_playlists": len(test_pids),
                    "test_fraction": test_fraction})
    summary = _timed(summary, t0)
    _save_json(summary, "agent2_filter_report.json")
    DONE.add("filtering")
    return summary


# ---------------------------------------------------------------- Agent 3
@tool
def tool_build_transactions(level: str = None) -> dict:
    """Build one transaction (set of items) per playlist, for the train and the test playlists.

    The item level comes from the user's parameters: 'track' -> items are track
    URIs; 'artist' -> items are artist URIs (denser, fewer unique items). Until
    outlier removal is approved, the mining data is these transactions unchanged.

    Args:
        level: "artist" or "track".
        Note: optional; the tool always uses the user's parameters.

    Returns:
        Summary dict with transaction counts and item statistics for train/test.
    """
    if err := _check("feature_extraction"):
        return {"error": err}
    t0 = time.perf_counter()
    level = PARAMS["level"]
    df = _load("filtered.pkl")
    train_pids, test_pids = _load("train_pids.pkl"), _load("test_pids.pkl")
    train_tx, train_summary = preprocess.build_transactions(df[df["pid"].isin(train_pids)], level)
    test_tx, test_summary = preprocess.build_transactions(df[df["pid"].isin(test_pids)], level)
    _save(train_tx, f"tx_{level}_raw_train.pkl")
    _save(test_tx, f"tx_{level}_raw_test.pkl")
    # working copies (= "without outlier removal"); Agent 4 replaces them if approved
    _save(train_tx, f"tx_{level}_train.pkl")
    _save(test_tx, f"tx_{level}_test.pkl")
    _save(False, f"outliers_applied_{level}.pkl")

    summary = {"level": level, "item_type": f"Spotify {level} URI", "train": train_summary,
               "test": test_summary}
    summary = _timed(summary, t0)
    _save_json(summary, f"agent3_transactions_{level}_report.json")
    DONE.add("feature_extraction")
    return summary


# ---------------------------------------------------------------- Agent 4
def _outliers(level):
    train_tx = _load(f"tx_{level}_raw_train.pkl")
    test_tx = _load(f"tx_{level}_raw_test.pkl")
    clean_train, summary = preprocess.remove_outliers(train_tx, config.IQR_K, config.MIN_ITEM_COUNT)
    vocab = {i for t in clean_train for i in t}
    eval_test = [[i for i in t if i in vocab] for t in test_tx]
    eval_test = [t for t in eval_test if len(t) >= 2]
    summary["test_playlists_before"] = len(test_tx)
    summary["test_playlists_after_vocab_restriction"] = len(eval_test)
    return clean_train, eval_test, summary


@tool
def tool_detect_outliers(level: str = None) -> dict:
    """Detect outlier playlists and extremely rare items WITHOUT changing any data.

    Method: a playlist is an outlier when its length lies outside
    [Q1 - k*IQR, Q3 + k*IQR]; an item is extremely rare when it appears in
    fewer than config.MIN_ITEM_COUNT training playlists (k = config.IQR_K).

    Args:
        level: "artist" or "track".
        Note: optional; the tool always uses the user's parameters.

    Returns:
        Summary dict: method, bounds, and how many outliers were found (nothing is removed).
    """
    if err := _check("outlier_detection"):
        return {"error": err}
    t0 = time.perf_counter()
    level = PARAMS["level"]
    _, _, summary = _outliers(level)
    OUTLIERS["detected"] = True
    summary["data_changed"] = False
    summary["next"] = "the main agent must now ask the user whether to remove these outliers"
    summary = _timed(summary, t0)
    _save_json(summary, f"agent4_outliers_{level}_report.json")
    return summary


@tool
def tool_remove_outliers(level: str = None) -> dict:
    """Remove the detected outlier playlists and rare items from the mining data (permanent change).

    Only works after the user approved the removal through the main agent.
    The hold-out test playlists are not trimmed, only restricted to the
    training item vocabulary.

    Args:
        level: "artist" or "track".
        Note: optional; the tool always uses the user's parameters.

    Returns:
        Summary dict: method, bounds, outliers removed, items and playlists kept.
    """
    if not OUTLIERS["detected"]:
        return {"error": "Outliers were not detected yet: call tool_detect_outliers first. No data was changed."}
    if OUTLIERS["approved"] is not True:
        return {"error": "Not approved. The main agent must get the user's approval "
                         "(ask_user_approval with action='remove_outliers') first. No data was changed."}
    t0 = time.perf_counter()
    level = PARAMS["level"]
    clean_train, eval_test, summary = _outliers(level)
    _save(clean_train, f"tx_{level}_train.pkl")
    _save(eval_test, f"tx_{level}_test.pkl")
    _save(True, f"outliers_applied_{level}.pkl")
    OUTLIERS["approved"] = None  # one approval = one removal
    summary["data_changed"] = True
    summary = _timed(summary, t0)
    _save_json(summary, f"agent4_outliers_{level}_report.json")
    DONE.add("outlier_detection")
    return summary


# ---------------------------------------------------------------- Agent 5
@tool
def tool_run_algorithms(level: str = None, min_support: float = None,
                        min_confidence: float = None, min_lift: float = None) -> dict:
    """Run Apriori, FP-Growth and Eclat on the same training transactions with the same thresholds.

    level, min_support, min_confidence and min_lift come from the user's
    parameters. Saves the frequent itemsets and rules of each algorithm.

    Args:
        level: "artist" or "track".
        Note: optional; the tool always uses the user's parameters.
        min_support: minimum support.
        Note: optional; the tool always uses the user's parameters.
        min_confidence: minimum confidence.
        Note: optional; the tool always uses the user's parameters.
        min_lift: minimum lift.
        Note: optional; the tool always uses the user's parameters.

    Returns:
        Summary dict: parameters, and per algorithm runtime, peak memory,
        itemset and rule counts; whether all three found the same itemsets.
    """
    if err := _check("algorithm_execution"):
        return {"error": err}
    t0 = time.perf_counter()
    level, min_support = PARAMS["level"], PARAMS["min_support"]
    min_confidence, min_lift = PARAMS["min_confidence"], PARAMS["min_lift"]
    tx = _load(f"tx_{level}_train.pkl")
    per_algo, freqs = {}, {}
    for algo in algorithms.ALGORITHMS:
        freq, stats = algorithms.mine(tx, algo, min_support)
        rules = algorithms.make_rules(freq, len(tx), min_confidence, min_lift)
        _save(freq, f"{level}_freq_{algo}.pkl")
        _save(rules, f"{level}_rules_{algo}.pkl")
        stats["rules_found"] = len(rules)
        per_algo[algo] = stats
        freqs[algo] = freq

    agree = (algorithms.same_result(freqs["apriori"], freqs["fpgrowth"])
             and algorithms.same_result(freqs["apriori"], freqs["eclat"]))
    summary = {"level": level, "min_support": min_support, "min_confidence": min_confidence,
               "min_lift": min_lift, "transactions": len(tx),
               "outlier_removal_applied": _load(f"outliers_applied_{level}.pkl"),
               "per_algorithm": per_algo, "same_itemsets_all_three": agree}
    summary = _timed(summary, t0)
    _save_json(summary, f"agent5_algorithms_{level}_report.json")
    DONE.add("algorithm_execution")
    return summary


# ---------------------------------------------------------------- Agent 6
@tool
def tool_evaluate(level: str = None) -> dict:
    """Evaluate the three algorithms' rules with support, confidence, lift and on the unseen hold-out playlists.

    For the top rules by lift it measures the hold-out confidence and lift
    and a one-sided binomial test (does the rule still hold on new data?).
    The number of top rules checked is config.TOP_N_RULES.

    Args:
        level: "artist" or "track".
        Note: optional; the tool always uses the user's parameters.

    Returns:
        Summary dict with per-algorithm rule statistics and hold-out results.
    """
    if err := _check("evaluation"):
        return {"error": err}
    t0 = time.perf_counter()
    level = PARAMS["level"]
    test_tx = _load(f"tx_{level}_test.pkl")
    per_algo, details = {}, {}
    for algo in algorithms.ALGORITHMS:
        per_algo[algo], details[algo] = algorithms.evaluate_rules(
            _load(f"{level}_rules_{algo}.pkl"), test_tx, config.TOP_N_RULES)
    summary = {"level": level, "test_playlists": len(test_tx), "per_algorithm": per_algo}
    summary = _timed(summary, t0)
    # the full per-rule table goes to the file / GUI, the agent only gets the summary
    _save_json({**summary, "top_rules": details}, f"agent6_evaluation_{level}_report.json")
    DONE.add("evaluation")
    return summary
