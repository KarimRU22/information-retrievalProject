"""All charts, used by both the GUI (Screen 3) and the report.

Each function takes the result dicts and returns a matplotlib Figure.
Run `python src/plots.py` to save every chart as PNG into report/figures/.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

ALGOS = ["apriori", "fpgrowth", "eclat"]
COLORS = {"apriori": "#4C72B0", "fpgrowth": "#DD8452", "eclat": "#55A868"}
LABELS = {"apriori": "Apriori", "fpgrowth": "FP-Growth", "eclat": "Eclat"}


def _fig(ncols=1, w=5.5, h=3.4):
    fig, axes = plt.subplots(1, ncols, figsize=(w * ncols, h))
    return fig, axes


def algo_comparison(algo_report):
    """Runtime and peak memory of the three algorithms (one Agent 5 run)."""
    fig, (a1, a2) = _fig(2, 4.2)
    per = algo_report["per_algorithm"]
    names = [LABELS[a] for a in per]
    cols = [COLORS[a] for a in per]
    a1.bar(names, [s["runtime_s"] for s in per.values()], color=cols)
    a1.set_ylabel("runtime (s)"); a1.set_title("Runtime")
    a2.bar(names, [s["peak_memory_mb"] for s in per.values()], color=cols)
    a2.set_ylabel("peak memory (MB)"); a2.set_title("Memory")
    fig.tight_layout()
    return fig


def runtime_vs_size(exp):
    fig, (a1, a2) = _fig(2, 4.4)
    sizes = list(exp["runtime_vs_size"])
    for a in ALGOS:
        a1.plot(sizes, [exp["runtime_vs_size"][s]["per_algorithm"][a]["runtime_s"] for s in sizes],
                marker="o", color=COLORS[a], label=LABELS[a])
        a2.plot(sizes, [exp["runtime_vs_size"][s]["per_algorithm"][a]["peak_memory_mb"] for s in sizes],
                marker="o", color=COLORS[a], label=LABELS[a])
    a1.set_xlabel("share of the 20,000-playlist sample"); a1.set_ylabel("runtime (s)")
    a1.set_title("Algorithm runtime vs dataset size")
    a2.set_xlabel("share of the 20,000-playlist sample"); a2.set_ylabel("peak memory (MB)")
    a2.set_title("Algorithm memory vs dataset size")
    a1.legend()
    fig.tight_layout()
    return fig


def agent_steps_vs_size(exp):
    fig, ax = _fig(1, 7, 3.4)
    sizes = list(exp["runtime_vs_size"])
    steps = list(exp["runtime_vs_size"][sizes[0]]["agent_step_runtime_s"])
    width = 0.8 / len(sizes)
    for i, s in enumerate(sizes):
        vals = [exp["runtime_vs_size"][s]["agent_step_runtime_s"][k] for k in steps]
        ax.bar([j + i * width for j in range(len(steps))], vals, width, label=s)
    ax.set_xticks([j + width for j in range(len(steps))])
    ax.set_xticklabels([k.split("_", 1)[1].replace("_", "\n") for k in steps], fontsize=8)
    ax.set_ylabel("runtime (s)"); ax.set_title("Computation time of each task agent vs dataset size")
    ax.legend(title="data size")
    fig.tight_layout()
    return fig


def min_support_effect(exp):
    fig, (a1, a2) = _fig(2, 4.4)
    sweep = exp["effect_of_min_support"]
    xs = [float(k) for k in sweep]
    for a in ALGOS:
        a1.plot(xs, [sweep[k][a]["runtime_s"] for k in sweep], marker="o", color=COLORS[a], label=LABELS[a])
    a1.set_xlabel("min_support"); a1.set_ylabel("runtime (s)"); a1.set_title("Runtime vs min_support")
    a1.legend()
    a2.plot(xs, [sweep[k]["apriori"]["frequent_itemsets"] for k in sweep], marker="o", label="frequent itemsets")
    a2.plot(xs, [sweep[k]["apriori"]["rules_found"] for k in sweep], marker="s", label="rules")
    a2.set_yscale("log"); a2.set_xlabel("min_support"); a2.set_ylabel("count (log scale)")
    a2.set_title("Itemsets and rules vs min_support\n(identical for all three)")
    a2.legend()
    fig.tight_layout()
    return fig


def outlier_effect(exp):
    fig, (a1, a2) = _fig(2, 4.4)
    eff = exp["effect_of_outlier_removal"]
    keys = ["without_outlier_removal", "with_outlier_removal"]
    for i, k in enumerate(keys):
        per = eff[k]["per_algorithm"]
        xs = [j + i * 0.38 for j in range(3)]
        lab = "without" if i == 0 else "with"
        a1.bar(xs, [per[a]["runtime_s"] for a in ALGOS], 0.38, label=lab, alpha=0.6 if i == 0 else 1,
               color=[COLORS[a] for a in ALGOS], edgecolor="black", hatch="//" if i == 0 else "")
        a2.bar(xs, [per[a]["peak_memory_mb"] for a in ALGOS], 0.38, label=lab, alpha=0.6 if i == 0 else 1,
               color=[COLORS[a] for a in ALGOS], edgecolor="black", hatch="//" if i == 0 else "")
    for ax, t, y in ((a1, "Runtime", "runtime (s)"), (a2, "Peak memory", "peak memory (MB)")):
        ax.set_xticks([j + 0.19 for j in range(3)]); ax.set_xticklabels([LABELS[a] for a in ALGOS])
        ax.set_title(f"{t}: with / without outlier removal"); ax.set_ylabel(y); ax.legend()
    fig.tight_layout()
    return fig


def significance(exp):
    fig, ax = _fig(1, 5, 3.2)
    ms = exp["significance"]["runtime_mean_std_s"]
    ax.bar([LABELS[a] for a in ALGOS], [ms[a][0] for a in ALGOS], yerr=[ms[a][1] for a in ALGOS],
           capsize=6, color=[COLORS[a] for a in ALGOS])
    ax.set_ylabel("runtime (s), mean ± std")
    ax.set_title(f"Runtime over {exp['significance']['repeats']} repeated runs")
    fig.tight_layout()
    return fig


def holdout(eval_report, algo="eclat"):
    """Training vs hold-out confidence of the top rules (same rules for all three)."""
    fig, ax = _fig(1, 4.6, 3.6)
    rows = [r for r in eval_report["top_rules"][algo] if r["holdout_confidence"] is not None]
    ax.scatter([r["train_confidence"] for r in rows], [r["holdout_confidence"] for r in rows],
               color=COLORS[algo])
    lim = [0, 1]
    ax.plot(lim, lim, "--", color="grey", label="hold-out = train")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("confidence on training playlists"); ax.set_ylabel("confidence on hold-out playlists")
    ax.set_title("Top rules: do they hold on unseen data?"); ax.legend()
    fig.tight_layout()
    return fig


def llm_per_agent(llm_rows):
    fig, (a1, a2) = _fig(2, 4.6)
    calls, secs = defaultdict(int), defaultdict(float)
    for r in llm_rows:
        calls[r["agent"]] += 1
        secs[r["agent"]] += r["duration_s"]
    names = sorted(calls, key=lambda k: -secs[k])
    short = [n.replace("_agent", "").replace("_", "\n") for n in names]
    a1.bar(short, [calls[n] for n in names], color="#4C72B0"); a1.set_title("LLM calls per agent")
    a2.bar(short, [secs[n] for n in names], color="#DD8452"); a2.set_title("LLM time per agent (s)")
    for ax in (a1, a2):
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    return fig


def all_llm_rows():
    """All LLM log lines that belong to a run (lines from the old log format have no run_id)."""
    path = config.RESULTS_DIR / "llm_log.jsonl"
    if not path.exists():
        return []
    return [r for r in (json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
            if r.get("run_id")]


def load_llm_rows(run_id=None):
    """LLM log lines of one run (default: the latest run)."""
    rows = all_llm_rows()
    run_id = run_id or (rows[-1]["run_id"] if rows else None)
    return [r for r in rows if r.get("run_id") == run_id]


def save_all(out_dir=config.ROOT / "report" / "figures", run_id=None):
    """run_id: the workflow run whose LLM cost is plotted (default: the first run in the log)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    r = config.RESULTS_DIR
    exp = json.loads((r / "experiments.json").read_text())
    figs = {"fig_runtime_vs_size": runtime_vs_size(exp), "fig_agent_steps_vs_size": agent_steps_vs_size(exp),
            "fig_min_support": min_support_effect(exp), "fig_outliers": outlier_effect(exp),
            "fig_significance": significance(exp)}
    if (r / "agent5_algorithms_artist_report.json").exists():
        figs["fig_algo_comparison"] = algo_comparison(json.loads((r / "agent5_algorithms_artist_report.json").read_text()))
    if (r / "agent6_evaluation_artist_report.json").exists():
        figs["fig_holdout"] = holdout(json.loads((r / "agent6_evaluation_artist_report.json").read_text()))
    rows = all_llm_rows()
    if rows:
        figs["fig_llm_per_agent"] = llm_per_agent(load_llm_rows(run_id or rows[0]["run_id"]))
    for name, fig in figs.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150)
        print("saved", out_dir / f"{name}.png")


if __name__ == "__main__":
    # python src/plots.py ["run id" for the LLM-cost chart]
    save_all(run_id=sys.argv[1] if len(sys.argv) > 1 else None)
