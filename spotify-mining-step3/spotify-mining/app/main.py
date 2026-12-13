"""Streamlit GUI -- three screens: Dataset Manager, Workflow Runner & Agent
Monitor, Results & Analysis.

Run with:  streamlit run app/main.py
"""
import io
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config  # noqa: E402
import plots  # noqa: E402
import preprocess  # noqa: E402

from controller import controller  # noqa: E402

RESULTS_DIR = config.RESULTS_DIR
PROCESSED_DIR = config.ROOT / "data" / "processed"
TASK_AGENTS = ["data_transformation_agent", "data_filtering_agent", "feature_extraction_agent",
               "outlier_detection_agent", "algorithm_execution_agent", "evaluation_agent"]

st.set_page_config(page_title="Mining Spotify Playlists", layout="wide")


def load_json(name: str):
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def load_pickle(name: str):
    return preprocess.load(name) if (PROCESSED_DIR / name).exists() else None


def show_fig(fig, filename: str):
    """Show a chart and offer it as a PNG download (for the report)."""
    st.pyplot(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    st.download_button(f"Download {filename}.png", buf.getvalue(), f"{filename}.png", "image/png",
                       key=f"dl_{filename}")
    plt.close(fig)


# ---------------------------------------------------------------- Screen 1
@st.cache_data
def load_table(mtime: float):
    """The clean table made by Agent 1 (cached until the file changes)."""
    df = preprocess.load("transformed.pkl")
    playlists = df.groupby("pid").agg(name=("playlist_name", "first"), tracks=("track_uri", "nunique"),
                                      artists=("artist_uri", "nunique"),
                                      followers=("num_followers", "first")).reset_index()
    top_artists = df.groupby("artist_name")["pid"].nunique().sort_values(ascending=False).head(15)
    features = pd.DataFrame({"type": df.dtypes.astype(str), "missing": df.isna().sum(),
                             "unique_values": df.nunique()})
    return df, playlists, top_artists, features


def screen_dataset_manager():
    st.header("📊 Dataset Manager")
    path = PROCESSED_DIR / "transformed.pkl"
    if not path.exists():
        st.info("No data yet. Start a workflow on the **Workflow Runner** screen "
                "(Agent 1 samples and transforms the data), then come back here.")
        return
    df, playlists, top_artists, features = load_table(path.stat().st_mtime)

    c = st.columns(5)
    c[0].metric("Playlists", f"{len(playlists):,}")
    c[1].metric("Playlist-track rows", f"{len(df):,}")
    c[2].metric("Unique tracks", f"{df['track_uri'].nunique():,}")
    c[3].metric("Unique artists", f"{df['artist_uri'].nunique():,}")
    c[4].metric("Avg tracks / playlist", f"{playlists['tracks'].mean():.1f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Features")
        st.dataframe(features, width="stretch")
    with right:
        st.subheader("Preprocessing reports (Agents 1-4)")
        for name in ["agent1_transform_report.json", "agent2_filter_report.json",
                     "agent3_transactions_artist_report.json", "agent4_outliers_artist_report.json",
                     "agent3_transactions_track_report.json", "agent4_outliers_track_report.json"]:
            rep = load_json(name)
            if rep:
                with st.expander(name.replace("_report.json", "")):
                    st.json(rep)

    st.subheader("Distributions")
    d1, d2 = st.columns(2)
    with d1:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.hist(playlists["tracks"], bins=40, color="#4C72B0")
        ax.set_xlabel("tracks per playlist"); ax.set_ylabel("playlists")
        ax.set_title("Playlist length")
        st.pyplot(fig)
    with d2:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.barh(top_artists.index[::-1], top_artists.values[::-1], color="#55A868")
        ax.set_xlabel("playlists containing the artist"); ax.set_title("Top 15 artists")
        ax.tick_params(axis="y", labelsize=7)
        st.pyplot(fig)

    st.subheader("Explore playlists")
    f1, f2, f3 = st.columns(3)
    name_filter = f1.text_input("Playlist name contains")
    artist_filter = f2.text_input("Contains artist")
    max_len = int(playlists["tracks"].max())
    lo, hi = f3.slider("Number of tracks", 0, max_len, (0, max_len))
    view = playlists[(playlists["tracks"] >= lo) & (playlists["tracks"] <= hi)]
    if name_filter:
        view = view[view["name"].str.contains(name_filter, case=False, na=False)]
    if artist_filter:
        pids = df.loc[df["artist_name"].str.contains(artist_filter, case=False, na=False), "pid"].unique()
        view = view[view["pid"].isin(pids)]
    st.caption(f"{len(view):,} of {len(playlists):,} playlists match")
    st.dataframe(view.head(200), width="stretch", hide_index=True)
    if len(view):
        pid = st.selectbox("Show the tracks of playlist (pid)", view["pid"].head(200))
        st.dataframe(df[df["pid"] == pid][["pos", "track_name", "artist_name"]], width="stretch",
                     hide_index=True)


# ---------------------------------------------------------------- Screen 2
def screen_workflow_runner():
    st.header("🤖 Workflow Runner & Agent Monitor")
    if "event_log" not in st.session_state:
        st.session_state.event_log = []

    with st.form("workflow_form"):
        request = st.text_area(
            "Describe the task in natural language",
            value="Apply association rule mining to the Spotify playlists. Use Apriori, FP-Growth "
                  "and Eclat, remove outlier playlists and rare artists, and compare the three algorithms.",
            height=80)
        c1, c2, c3, c4, c5 = st.columns(5)
        n_playlists = c1.number_input("Sample size", 1000, 100000, 20000, step=1000)
        level = c2.selectbox("Item level", ["artist", "track"])
        min_support = c3.number_input("min_support", 0.001, 0.9, 0.05, step=0.01, format="%.3f")
        min_confidence = c4.number_input("min_confidence", 0.0, 1.0, 0.3, step=0.05)
        min_lift = c5.number_input("min_lift", 0.0, 10.0, 1.0, step=0.1)
        submitted = st.form_submit_button("Start Workflow", disabled=controller.running)
    if submitted and not controller.running:
        st.session_state.event_log = []
        params = {"n_playlists": int(n_playlists), "level": level, "min_support": float(min_support),
                  "min_confidence": float(min_confidence), "min_lift": float(min_lift)}
        controller.start(f"{request}\n\nParameters: sample {n_playlists} playlists, level={level}, "
                         f"min_support={min_support}, min_confidence={min_confidence}, min_lift={min_lift}.",
                         params=params)

    live_monitor()


def task_status(events):
    """Status of each task agent in the current request (events after the last user request)."""
    start = max((i for i, e in enumerate(events) if e.get("type") == "user_request"), default=0)
    rows = {a: {"agent": a, "status": "waiting", "runs": 0, "last_duration_s": None, "llm_calls": 0}
            for a in TASK_AGENTS}
    for e in events[start:]:
        if e.get("type") == "task_start":
            rows[e["to"]].update(status="running", runs=rows[e["to"]]["runs"] + 1)
        elif e.get("type") == "task_report":
            rows[e["from"]].update(status=e["status"], last_duration_s=e["duration_s"])
        elif e.get("type") == "llm_call" and e["agent"] in rows:
            rows[e["agent"]]["llm_calls"] += 1
    return pd.DataFrame(rows.values())


# Redraws only this part of the page every second while the workflow runs.
@st.fragment(run_every="1s")
def live_monitor():
    st.session_state.event_log.extend(controller.drain_events())
    events = st.session_state.event_log

    if controller.pending_approval:
        st.warning(f"**Main agent asks:** {controller.pending_approval}")
        c1, c2 = st.columns(2)
        if c1.button("✅ Approve", key=f"approve_{len(events)}"):
            controller.answer_approval(True)
            st.rerun(scope="fragment")
        if c2.button("❌ Reject", key=f"reject_{len(events)}"):
            controller.answer_approval(False)
            st.rerun(scope="fragment")

    status = task_status(events)
    if controller.running:
        running = status[status["status"] == "running"]["agent"].tolist()
        st.info(f"⏳ Running... current agent: **{running[0] if running else 'main_agent'}**")
    done = int((status["status"] == "done").sum())
    st.progress(done / len(TASK_AGENTS), text=f"{done} of {len(TASK_AGENTS)} task agents finished")
    st.dataframe(status, width="stretch", hide_index=True)

    st.subheader("Messages: user ↔ main agent ↔ task agents")
    msgs = [e for e in events if e.get("type") not in ("llm_call", "done")]
    if msgs:
        st.dataframe(pd.DataFrame(msgs)[["timestamp", "type", "from", "to", "message"]],
                     width="stretch", height=300, hide_index=True)
    else:
        st.caption("No messages yet.")

    calls = [e for e in events if e.get("type") == "llm_call"]
    with st.expander(f"LLM calls ({len(calls)})"):
        if calls:
            st.dataframe(pd.DataFrame(calls)[["timestamp", "agent", "duration_s", "n_messages_sent",
                                              "message_sent", "answer"]], width="stretch", hide_index=True)

    if controller.result and not controller.running:
        st.subheader("Final report")
        st.success(controller.result["final_answer"])
        with st.form("follow_up_form"):
            follow = st.text_input("Follow-up request to the main agent",
                                   placeholder="e.g. Lower min_support to 0.03 and run only the last two agents again.")
            if st.form_submit_button("Send follow-up") and follow:
                controller.start(follow, follow_up=True)
                st.rerun(scope="fragment")


# ---------------------------------------------------------------- Screen 3
def readable(items, names):
    return ", ".join(str(names.get(i, i)) for i in items)


def screen_results_analysis():
    st.header("📈 Results & Analysis")
    level = st.selectbox("Level", ["artist", "track"], key="results_level")
    algo_report = load_json(f"agent5_algorithms_{level}_report.json")
    eval_report = load_json(f"agent6_evaluation_{level}_report.json")
    names = load_pickle("names.pkl") or {}

    if algo_report:
        st.subheader("Side-by-side comparison of the three algorithms")
        st.caption(f"level={level}, min_support={algo_report['min_support']}, "
                   f"min_confidence={algo_report['min_confidence']}, min_lift={algo_report['min_lift']}, "
                   f"{algo_report.get('transactions', '?')} training playlists, outlier removal applied: "
                   f"{algo_report.get('outlier_removal_applied', '?')}, same itemsets in all three: "
                   f"**{algo_report['same_itemsets_all_three']}**")
        rows = []
        for algo, s in algo_report["per_algorithm"].items():
            row = {"algorithm": algo, "runtime_s": s["runtime_s"], "peak_memory_mb": s["peak_memory_mb"],
                   "frequent_itemsets": s["frequent_itemsets"], "max_itemset_size": s["max_itemset_size"],
                   "rules": s["rules_found"]}
            if eval_report and "top_rules" in eval_report:  # current report format
                e = eval_report["per_algorithm"][algo]
                row.update({"mean_confidence": e["mean_rule_confidence"], "mean_lift": e["mean_rule_lift"],
                            "holdout_confidence_top10": e["mean_holdout_confidence"],
                            "holdout_lift_top10": e["mean_holdout_lift"],
                            "significant_top10": e["significant_rules_p_lt_0.05"]})
            rows.append(row)
        comp = pd.DataFrame(rows).set_index("algorithm")
        st.dataframe(comp, width="stretch")
        st.download_button("Export comparison table (CSV)", comp.to_csv().encode(), f"comparison_{level}.csv")
        show_fig(plots.algo_comparison(algo_report), f"algo_comparison_{level}")

        st.subheader("Output examples: discovered rules")
        for algo in algo_report["per_algorithm"]:
            rules = load_pickle(f"{level}_rules_{algo}.pkl")
            if rules is None or not len(rules):
                continue
            with st.expander(f"{algo}: top rules by lift ({len(rules)} rules)"):
                shown = rules.copy()
                shown["antecedents"] = shown["antecedents"].map(lambda s: readable(s, names))
                shown["consequents"] = shown["consequents"].map(lambda s: readable(s, names))
                st.dataframe(shown.head(15), width="stretch", hide_index=True)
                st.download_button(f"Export {algo} rules (CSV)", shown.to_csv(index=False).encode(),
                                   f"{level}_rules_{algo}.csv", key=f"rules_{algo}_{level}")

        if eval_report and "top_rules" in eval_report:
            st.subheader(f"Hold-out validation on {eval_report['test_playlists']:,} unseen playlists (Agent 6)")
            algo = st.selectbox("Algorithm", list(eval_report["top_rules"]), key="holdout_algo")
            top = pd.DataFrame(eval_report["top_rules"][algo])
            if len(top):
                top["antecedents"] = top["antecedents"].map(lambda s: readable(s, names))
                top["consequents"] = top["consequents"].map(lambda s: readable(s, names))
                st.dataframe(top, width="stretch", hide_index=True)
                show_fig(plots.holdout(eval_report, algo), f"holdout_{level}_{algo}")
    else:
        st.info(f"No workflow results yet for level='{level}'. Run the workflow first.")

    st.divider()
    st.subheader("Performance analysis (python src/experiments.py)")
    exp = load_json("experiments.json")
    if not exp:
        st.info("Run `python src/experiments.py` to create the performance analysis.")
        return
    tabs = st.tabs(["Dataset size", "Task agents", "min_support", "Outlier removal", "Significance", "LLM cost"])
    with tabs[0]:
        show_fig(plots.runtime_vs_size(exp), "fig_runtime_vs_size")
    with tabs[1]:
        show_fig(plots.agent_steps_vs_size(exp), "fig_agent_steps_vs_size")
        st.dataframe(pd.DataFrame({k: v["agent_step_runtime_s"] for k, v in exp["runtime_vs_size"].items()}),
                     width="stretch")
    with tabs[2]:
        show_fig(plots.min_support_effect(exp), "fig_min_support")
    with tabs[3]:
        show_fig(plots.outlier_effect(exp), "fig_outliers")
    with tabs[4]:
        show_fig(plots.significance(exp), "fig_significance")
        st.dataframe(pd.DataFrame(exp["significance"]["paired_t_tests"]).T, width="stretch")
    with tabs[5]:
        rows = plots.load_llm_rows()
        if rows:
            show_fig(plots.llm_per_agent(rows), "fig_llm_per_agent")
        else:
            st.caption("No LLM log yet.")
    if st.button("Save all charts to report/figures/"):
        plots.save_all()
        st.success("Charts saved to report/figures/")


# ---------------------------------------------------------------- Nav
PAGES = {
    "1. Dataset Manager": screen_dataset_manager,
    "2. Workflow Runner & Agent Monitor": screen_workflow_runner,
    "3. Results & Analysis": screen_results_analysis,
}

st.sidebar.title("Mining Spotify Playlists")
st.sidebar.caption("BLM3120 Term Project -- Association Rule Mining")
choice = st.sidebar.radio("Screen", list(PAGES.keys()))
PAGES[choice]()
