"""Streamlit GUI -- three required screens: Dataset Manager, Workflow Runner
& Agent Monitor, Results & Analysis.

Run with:  streamlit run app/main.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import config  # noqa: E402
import preprocess  # noqa: E402

from controller import controller  # noqa: E402

RESULTS_DIR = config.RESULTS_DIR
ALGO_COLORS = {"apriori": "#4C72B0", "fpgrowth": "#DD8452", "eclat": "#55A868"}

st.set_page_config(page_title="Mining Spotify Playlists", layout="wide")


def load_json(name: str):
    p = RESULTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def load_pickle(name: str):
    p = config.ROOT / "data" / "processed" / name
    if not p.exists():
        return None
    return preprocess.load(name)


# ---------------------------------------------------------------- Screen 1
def screen_dataset_manager():
    st.header("📊 Dataset Manager")
    stats = load_json("sample_stats.json")
    prep = load_json("preprocess_report.json")

    if not stats:
        st.info("No sample yet. Start a workflow on the **Workflow Runner** screen "
                 "(Agent 1 creates the sample), then come back here.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Playlists sampled", f"{stats['playlists']:,}")
    c2.metric("Unique tracks", f"{stats['unique_tracks']:,}")
    c3.metric("Unique artists", f"{stats['unique_artists']:,}")
    c4.metric("Avg tracks / playlist", stats["avg_tracks_per_playlist"])

    if prep:
        st.subheader("Preprocessing summary")
        rows = []
        for level in ("track", "artist"):
            tx_key, out_key = f"transactions_{level}", f"outliers_{level}"
            if tx_key in prep and out_key in prep:
                rows.append({
                    "level": level,
                    "unique_items": prep[tx_key]["unique_items"],
                    "avg_items/playlist": prep[tx_key]["avg_items"],
                    "playlists_before_outliers": prep[out_key]["playlists_before"],
                    "playlists_after_outliers": prep[out_key]["playlists_after"],
                    "items_kept": prep[out_key]["items_kept"],
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), width='stretch')

    sample_path = config.SAMPLE_DIR / "playlists.jsonl"
    if sample_path.exists():
        st.subheader("Explore a sample of playlists")
        n_show = st.slider("How many playlists to preview", 5, 200, 25)
        rows = []
        with sample_path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= 2000:
                    break
                p = json.loads(line)
                rows.append({"pid": p["pid"], "name": p.get("name"),
                             "num_tracks": p.get("num_tracks"),
                             "num_followers": p.get("num_followers")})
        df = pd.DataFrame(rows)
        name_filter = st.text_input("Filter by playlist name contains")
        lo, hi = st.slider("Filter by number of tracks", 0, int(df["num_tracks"].max()),
                            (0, int(df["num_tracks"].max())))
        filtered = df[(df["num_tracks"] >= lo) & (df["num_tracks"] <= hi)]
        if name_filter:
            filtered = filtered[filtered["name"].astype(str).str.contains(name_filter, case=False, na=False)]
        st.caption(f"{len(filtered)} of {len(df)} previewed playlists match")
        st.dataframe(filtered.head(n_show), width='stretch')

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.hist(df["num_tracks"], bins=30, color=ALGO_COLORS["apriori"])
        ax.set_xlabel("tracks per playlist")
        ax.set_ylabel("playlists")
        ax.set_title("Distribution of playlist length (first 2000 of sample)")
        st.pyplot(fig)


# ---------------------------------------------------------------- Screen 2
def screen_workflow_runner():
    st.header("🤖 Workflow Runner & Agent Monitor")

    if "event_log" not in st.session_state:
        st.session_state.event_log = []

    with st.form("workflow_form"):
        request = st.text_area(
            "Describe the task in natural language",
            value="Mine association rules from the Spotify playlists and compare "
                  "Apriori, FP-Growth and Eclat.",
            height=80,
        )
        c1, c2, c3 = st.columns(3)
        n_playlists = c1.number_input("Sample size (playlists)", 1000, 100000, 20000, step=1000)
        level = c2.selectbox("Item level", ["artist", "track"])
        min_support = c3.number_input("min_support", 0.001, 0.9, 0.05, step=0.01, format="%.3f")
        c4, c5 = st.columns(2)
        min_confidence = c4.number_input("min_confidence", 0.0, 1.0, 0.3, step=0.05)
        min_lift = c5.number_input("min_lift", 0.0, 10.0, 1.0, step=0.1)
        submitted = st.form_submit_button("Start Workflow", disabled=controller.running)

    if submitted and not controller.running:
        full_request = (
            f"{request}\n\nUse these exact parameters: sample {n_playlists} playlists, "
            f"level={level}, min_support={min_support}, min_confidence={min_confidence}, "
            f"min_lift={min_lift}."
        )
        st.session_state.event_log = []
        controller.start(full_request)

    live_monitor()


# Auto-refreshing fragment: redraws only this part of the page every second
# while the workflow runs, instead of blocking the whole script with
# time.sleep()+st.rerun() (which can desync the frontend and duplicate output).
@st.fragment(run_every="1s")
def live_monitor():
    for ev in controller.drain_events():
        st.session_state.event_log.append(ev)

    if controller.pending_approval:
        st.warning(f"**Main agent asks:** {controller.pending_approval}")
        c1, c2 = st.columns(2)
        if c1.button("✅ Approve", key=f"approve_{len(st.session_state.event_log)}"):
            controller.answer_approval(True)
            st.rerun(scope="fragment")
        if c2.button("❌ Reject", key=f"reject_{len(st.session_state.event_log)}"):
            controller.answer_approval(False)
            st.rerun(scope="fragment")

    if controller.running:
        last_agent = next((e["agent"] for e in reversed(st.session_state.event_log)
                            if e.get("type") == "llm_call"), "starting up")
        st.info(f"⏳ Running... current agent: **{last_agent}**")

    st.subheader("Agent messages (main agent ↔ task agents, every LLM call)")
    log_rows = [e for e in st.session_state.event_log if e.get("type") == "llm_call"]
    if log_rows:
        st.dataframe(pd.DataFrame(log_rows)[["agent", "timestamp", "duration_s", "answer"]],
                     width='stretch', height=300)
    else:
        st.caption("No agent activity yet.")

    if controller.result and not controller.running:
        st.subheader("Final report")
        st.success(controller.result["final_answer"])


# ---------------------------------------------------------------- Screen 3
def screen_results_analysis():
    st.header("📈 Results & Analysis")
    level = st.selectbox("Level", ["artist", "track"], key="results_level")

    algo_report = load_json(f"agent5_algorithms_{level}_report.json")
    eval_report = load_json(f"agent6_evaluation_{level}_report.json")

    if not algo_report:
        st.info(f"No results yet for level='{level}'. Run the workflow first.")
        return

    st.subheader("Side-by-side algorithm comparison")
    rows = []
    for algo, s in algo_report["per_algorithm"].items():
        rows.append({"algorithm": algo, "runtime_s": s["runtime_s"], "peak_memory_mb": s["peak_memory_mb"],
                     "frequent_itemsets": s["frequent_itemsets"], "max_itemset_size": s["max_itemset_size"],
                     "rules_found": s["rules_found"]})
    comp_df = pd.DataFrame(rows).set_index("algorithm")
    st.dataframe(comp_df, width='stretch')
    st.caption(f"Same itemsets found by all three algorithms: **{algo_report['same_itemsets_all_three']}** "
               f"(min_support={algo_report['min_support']}, min_confidence={algo_report['min_confidence']}, "
               f"min_lift={algo_report['min_lift']})")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        algos = list(comp_df.index)
        ax.bar(algos, comp_df["runtime_s"], color=[ALGO_COLORS.get(a, "#888") for a in algos])
        ax.set_ylabel("runtime (s)")
        ax.set_title("Runtime by algorithm")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(algos, comp_df["peak_memory_mb"], color=[ALGO_COLORS.get(a, "#888") for a in algos])
        ax.set_ylabel("peak memory (MB)")
        ax.set_title("Memory by algorithm")
        st.pyplot(fig)

    for algo in algo_report["per_algorithm"]:
        rules = load_pickle(f"{level}_rules_{algo}.pkl")
        if rules is not None and len(rules):
            with st.expander(f"Top rules by lift -- {algo} ({len(rules)} rules total)"):
                st.dataframe(rules.head(10), width='stretch')
                csv = rules.to_csv(index=False).encode()
                st.download_button(f"Export {algo} rules as CSV", csv, f"{level}_rules_{algo}.csv",
                                    key=f"dl_{algo}_{level}")

    if eval_report:
        st.subheader("Hold-out validation (Agent 6)")
        st.caption(f"Evaluated on {eval_report['test_playlists']} unseen playlists")
        for algo, res in eval_report["per_algorithm"].items():
            top = res["top_rules_validated"]
            if not top:
                continue
            rates = [r["holdout_validation_rate"] for r in top if r["holdout_validation_rate"] is not None]
            avg_rate = sum(rates) / len(rates) if rates else None
            st.write(f"**{algo}**: {res['total_rules']} rules; "
                     f"avg hold-out validation rate of top rules = "
                     f"{avg_rate:.2%}" if avg_rate is not None else f"**{algo}**: no coverage in hold-out")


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
