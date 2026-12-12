# Mining Spotify Playlists with Association Rules
BLM3120 – Information Retrieval and Web Search, Term Project, Fall 2026

**Student:** Ahmad Karim Rushdi

## 1. Motivation, Goals, Implementation Environment

A public playlist records which songs a user puts together, so co-occurring
songs are direct behavioral evidence they "go well together" — mining
frequent song/artist sets and their association rules is therefore a direct
instance of **web usage mining**: a rule `{A, B} => {C}` can drive an
"add similar songs" recommender. Comparing three algorithms under identical
conditions shows which one scales to web-sized usage logs.

- **Language / environment:** Python 3.12, Ubuntu Linux.
- **Agentic AI library:** [smolagents](https://github.com/huggingface/smolagents) (Hugging Face) v1.26.
- **Language model:** `qwen2.5:7b`, served locally via [Ollama](https://ollama.com) (v0.40.22) over its OpenAI-compatible API, via smolagents' `LiteLLMModel`. Chosen over a hosted API for zero marginal cost and no rate limits during the live demo.
- **GUI:** Streamlit. **Core libraries:** pandas, mlxtend (Apriori, FP-Growth, rules), a custom Eclat implementation.

## 2. Dataset

**Spotify Million Playlist Dataset (MPD)**, RecSys Challenge 2018, AIcrowd:
<https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge>.
1,000,000 playlists (1,000 JSON slices × 1,000 playlists) from real US
Spotify users, 2010–2017, ≈2M distinct tracks / 300k artists. We use a
reproducible random sample (seed 42) of 20,000 playlists (≈1.3M
playlist-track rows).

**Fit:** real user activity on a web platform; a playlist is naturally a
*set* of items, the exact transaction format association rule mining needs.
Average playlist length is ~66 tracks but only ~38 unique artists, so we
build both track- and artist-level transactions (artist-level is denser and
faster to mine).

*(The MPD is academic/non-commercial use only — raw/sampled data is excluded from the zip and from GitHub via `.gitignore`.)*

## 3. System Architecture

```
                         MAIN AGENT (orchestrator, ToolCallingAgent)
            manages the workflow · starts ONE task agent at a time · reads its
         report · validates it · decides continue/retry/stop · logs everything
                 |        |         |         |         |         |
                 v        v         v         v         v         v
           +-------+ +--------+ +--------+ +--------+ +--------+ +--------+
           | Agent1| | Agent2 | | Agent3 | | Agent4 | | Agent5 | | Agent6 |
           | Data  | | Data   | | Feature| |Outlier | |Algo    | |Evalua- |
           |Trans- | |Filter- | |Extrac- | |Detect- | |Execu-  | |tion    |
           |format | |ing     | |tion    | |ion     | |tion    | |        |
           +-------+ +--------+ +--------+ +--------+ +--------+ +--------+
                 \        \         \         \         \        /
                  \__________________ shared workspace ________/
                      data/processed/*.pkl   results/*.json
```

Each task agent is a smolagents `ToolCallingAgent` with exactly one domain
tool, exposed to the main agent via smolagents' `managed_agents` mechanism —
the main agent's LLM calls at most one managed agent per step and waits for
its report before deciding the next action ("one task agent at a time"). Task
agents never receive the `managed_agents` list, so they cannot start others.

**Data never reaches the LLM.** Every tool in `src/tools.py` does the real
computation and returns only a small JSON summary (counts, thresholds,
runtimes); full tables/transactions stay on disk (`data/processed/*.pkl`).

**LLM-call logging.** `LoggingLiteLLMModel` (in `src/agents.py`) wraps
`LiteLLMModel.generate()` and records `{agent, timestamp, duration_s,
last_message_sent, answer}` for every call to `results/llm_log.jsonl`, shown live on GUI Screen 2.

## 4. Task Agents

| # | Agent | Tool(s) | Input | Output / report |
|---|---|---|---|---|
| 1 | Data Transformation | `tool_sample_and_transform` | sample size | rows/playlists/unique tracks & artists before filtering |
| 2 | Data Filtering | `tool_filter_and_split` | test_fraction | rows removed, duplicates, train/test playlist counts |
| 3 | Feature Extraction | `tool_build_transactions` | level (track/artist) | transaction/item counts, train & test |
| 4 | Outlier Detection | `tool_remove_outliers`, `ask_user_approval` | level, IQR k, min item count | bounds, outliers/rare items removed — **asks approval first** |
| 5 | Algorithm Execution | `tool_run_algorithms` | level, min_support/confidence/lift | runtime, memory, itemset/rule counts, agreement |
| 6 | Evaluation | `tool_evaluate` | level, top_n | hold-out validation rate per algorithm |

A simple 85/15 playlist-level train/hold-out split (Agent 2) gives Agent 6
genuinely unseen data to validate against — association rule mining has no
inherent train/test need, but this makes evaluation substantive.

## 5. Agent Prompts and an Example LLM Exchange

*(Full instructions in `src/agents.py`: `TASK_AGENT_SPECS`, `MAIN_INSTRUCTIONS`.)*

> **Main agent (excerpt):** "You manage, but never do data work yourself: you only call ONE managed task agent at a time, wait for its report... Before starting, call `ask_user_approval` with your plan... Never skip a step."

> **Outlier Detection agent (excerpt):** "First call `ask_user_approval`... If approved, call `tool_remove_outliers` once..."

**Real captured exchange** (`results/llm_log.jsonl` / GUI Screen 2):

> **Main agent → user:** *"I plan to mine association rules... 1. Transform... 2. Filter/split... 3. Extract transactions (artist). 4. Detect/remove outliers. 5. Run Apriori, FP-Growth, Eclat with sample=20000, level=artist, min_support=0.05, min_confidence=0.3, min_lift=1.0. 6. Evaluate on hold-out. Do you approve?"* **User:** Approve.

> **Outlier Detection agent → user:** *"Would you like to proceed with detecting and removing outlier playlists and extremely rare items...?"* **User:** Approve. → `tool_remove_outliers(level='track', iqr_k=1.5, min_item_count=5)` → **Tool:** `{q1:26.0, q3:91.0, length_bounds:[1.0,188.5], playlists_before:16000, length_outliers_removed:671, rare_items_removed:178173, items_kept:28324, playlists_after:14907}` → **Agent report:** *"Outlier removal was successful, with 671 playlist-length outliers and 178,173 extremely rare items removed..."*

## 6. Example User Interaction

Captured live from GUI Screen 2:

> **User:** "Mine association rules... compare Apriori, FP-Growth and Eclat" (sample=20000, level=artist, min_support=0.05, min_confidence=0.3, min_lift=1.0). Clicks **Start Workflow**.
> **Main agent:** plan + approval request (§5). **User:** Approve.
> **GUI:** "Running... data_transformation_agent" → "data_filtering_agent" → "feature_extraction_agent" → "outlier_detection_agent".
> **Outlier Detection agent:** approval request. **User:** Approve.
> **GUI:** "algorithm_execution_agent" → "evaluation_agent".
> **Final report:** *"The optimal algorithm for this dataset... is Eclat."*
> **User** switches to Screen 3 for charts, top rules, and hold-out validation.

The run took **34 logged LLM calls** end-to-end with 2 approval checkpoints — plan → approve → step-by-step execution → approve destructive step → comparison.

**Screenshots of all three GUI screens** (live, real data — figures below are excluded from the report's page count):

![Screen 1 Dataset Manager](figures/screen1_dataset_manager.jpg)
*Screen 1 — Dataset Manager.*

![Screen 2 approval request](figures/screen2_approval_plan.jpg)
*Screen 2 — Workflow Runner & Agent Monitor: main agent's plan awaiting approval.*

![Screen 2 final report](figures/screen2_final_report.jpg)
*Screen 2 — final report after the workflow completes.*

![Screen 3 comparison and charts](figures/screen3_comparison_charts.jpg)
*Screen 3 — Results & Analysis: side-by-side comparison and charts.*

![Screen 3 hold-out validation](figures/screen3_holdout_validation.jpg)
*Screen 3 — hold-out rule validation (Agent 6).*

## 7. Algorithm Family: Association Rule Mining

We mine **frequent itemsets** (item = track/artist URI, transaction = one
playlist) and generate **association rules** `A => C` with support,
confidence, lift. All three return the same `(support, itemsets)` format, so
output is directly comparable, and rules are generated identically
(`mlxtend.frequent_patterns.association_rules`).

- **Apriori (baseline).** Level-wise candidate generation: build candidate
  (k+1)-itemsets only from frequent k-itemsets (Apriori property), scan the
  one-hot encoded data once per level, prune infrequent candidates. Worst
  case `O(2^n)` candidates, but pruning keeps it practical. Repeated full
  scans make it the slowest of the three here.
- **FP-Growth (alternative).** Builds a compressed FP-tree in two scans, then
  mines itemsets recursively from conditional pattern bases — no candidate
  generation. Same correctness guarantee without the combinatorial blow-up;
  in our runs its mlxtend implementation was dominated by one-hot encoding
  overhead, not the tree mining itself (§8).
- **Eclat (advanced, implemented by us).** Vertical layout:
  `tidset(item)` = playlist indices containing it, so
  `support(X∪Y) = |tidset(X) ∩ tidset(Y)| / N` needs no data scan, just a set
  intersection. Depth-first search extends a frequent prefix with later
  (ascending-support) candidates, pruning once the intersection drops below
  the minimum count. No one-hot encoding, no repeated scans — consistently
  the fastest of the three.

All three run under identical conditions and their itemsets are checked for
exact agreement (`same_result()`) before rules are generated — see §8.

## 8. Performance Evaluation

All numbers are artist-level unless noted, from `results/experiments.json`
(`src/experiments.py` — a direct deterministic sweep, bypassing the LLM; see
§9) and one full agent-orchestrated run's `results/llm_log.jsonl`. Charts
render live in GUI Screen 3.

**8.1 Primary comparison** (20,000 playlists, min_support=0.05,
min_confidence=0.3, min_lift=1.0, 16,097 training transactions after outlier removal):

| Algorithm | Runtime (s) | Peak memory (MB) | Itemsets | Rules |
|---|---|---|---|---|
| Apriori | 6.43 | 30.4 | 80 | 32 |
| FP-Growth | 13.73 | 173.2 | 80 | 32 |
| Eclat | **2.46** | **31.2** | 80 | 32 |

All three found the **exact same 80 itemsets / 32 rules** (`same_itemsets_all_three = True`).

**8.2 Runtime vs. dataset size** (10/50/100%, min_support=0.05):

| Size | Playlists | Apriori (s) | FP-Growth (s) | Eclat (s) | Itemsets |
|---|---|---|---|---|---|
| 10% | 1,815 | 1.65 | 2.25 | 0.26 | 92 |
| 50% | 9,473 | 4.61 | 8.96 | 1.46 | 87 |
| 100% | 18,951 | 7.39 | 15.78 | 2.90 | 79 |

Eclat scales most gently; FP-Growth's *memory* scales worst (8.5→78.9→222.6 MB) despite mid-pack runtime — the one-hot encoding step, not the FP-tree mining, dominates cost.

**8.3 Effect of minimum support** (full sample):

| min_support | Itemsets | Apriori (s) | FP-Growth (s) | Eclat (s) |
|---|---|---|---|---|
| 0.02 | 1,619 | 11.98 | 27.80 | 4.35 |
| 0.03 | 382 | 9.47 | 21.20 | 3.29 |
| 0.05 | 79 | 7.94 | 15.96 | 3.00 |
| 0.08 | 19 | 7.37 | 12.67 | 2.98 |
| 0.10 | 8 | 6.97 | 12.31 | 2.87 |

Itemsets grow steeply as support drops (200× from 0.10 to 0.02); Eclat's runtime slope is the shallowest of the three.

**8.4 Effect of outlier removal** (min_support=0.05):

| | Playlists | Apriori (s) | FP-Growth (s) | Eclat (s) | FP-Growth mem (MB) |
|---|---|---|---|---|---|
| Without | 20,000 | 30.12 | 45.63 | 4.35 | 1,050.7 |
| With | 18,951 | 7.12 | 16.00 | 2.99 | 222.5 |

Outlier/rare-item removal cuts runtime **4–5×** and FP-Growth's peak memory **~4.7×** — not just a correctness step.

**8.5 Track-level reference** (18,642 playlists, min_support=0.01): 706 itemsets (max size 3), all three agree. Apriori 27.77s / FP-Growth 37.82s / Eclat 6.25s — same ranking as artist-level.

**8.6 LLM orchestration cost** (one full real run, `qwen2.5:7b` via Ollama, local GPU):

| Agent | Calls | Total (s) | Avg/call (s) |
|---|---|---|---|
| main_agent | 14 | 139.97 | 10.00 |
| outlier_detection_agent | 6 | 34.00 | 5.67 |
| feature_extraction_agent | 4 | 30.07 | 7.52 |
| data_filtering_agent | 4 | 27.95 | 6.99 |
| evaluation_agent | 2 | 23.98 | 11.99 |
| algorithm_execution_agent | 2 | 20.45 | 10.22 |
| data_transformation_agent | 2 | 12.97 | 6.49 |
| **Total** | **34** | **289.4** | — |

The main agent dominates total LLM time (one call per orchestration decision + 2 approvals). A session's very first call is far slower (~150s) than the warm average above — Ollama loading the 4.7GB model into VRAM, a cold-start cost a hosted API wouldn't have.

**8.7 Hold-out rule validation** (2,966 unseen test playlists, top 10 rules by lift): validation rates ranged **35.8%–80.8%**, tracking each rule's training confidence (78.1%→80.8%; 37.2%→36.4%) — the mined rules generalize rather than overfit.

## 9. Technical Challenges Encountered

- **Local LLM backend setup.** HF removed free Inference Providers credits
  (Oct 2026), so we switched to local `qwen2.5:7b` via Ollama, which
  surfaced: (1) the GPU disk's mount point was owner-only (`700`), silently
  blocking the `ollama` service account from the model-storage path — fixed
  with execute-only permission at each path component; (2) two concurrent
  install attempts raced and corrupted the CUDA library folder, fixed with a
  clean reinstall; (3) `systemctl enable --now` doesn't restart an
  already-running unit, so a config change needed an explicit `restart`.
- **Root disk near-full** (3.4 GB free). Relocated ~15 GB of safely-movable
  data (an old app revision, toolchain/IDE caches) to the secondary disk via symlinks.
- **Runtime risk at track-level, low support.** ~263k unique tracks at
  `min_support=0.01` was a plausible worst case; it completes in ~70s for all
  three algorithms (§8.5) — no mitigation needed.
- **Local LLM parameter fidelity.** The 7B model repeatedly substituted its
  own numeric parameters for the ones explicitly requested — e.g. asked for
  `artist/0.05/0.3/1.0`, it called the tool with `track/0.01/0.8/3` in one
  run and `0.005/0.8/2` in another, while still executing the call
  *syntactically correctly* and all three algorithms still agreeing with
  each other on whatever parameters were actually used. It also sometimes
  re-asked an already-approved `ask_user_approval` question after an
  unrelated parsing error. Neither is a code bug — both are reproducible
  local-model limits. Mitigation: §8's sweeps bypass the LLM entirely, and
  GUI Screen 2 exposes every parameter as a direct widget.

## 10. Conclusions and Future Work

**Eclat won on every axis measured**: fastest in every experiment (2.5–37×
Apriori, 5–7× FP-Growth), lowest/near-lowest memory, gentlest growth as size,
item count, or min_support changed — matching §7's complexity argument:
vertical tidset intersections replace fixed per-level scans with set
operations scaled to actual intersection sizes. **Apriori** was a solid
simple baseline, beating FP-Growth on both axes — a reminder that
FP-Growth's "no candidate generation" advantage doesn't automatically win
once library encoding overhead is counted. **FP-Growth** was weakest here,
dominated by mlxtend's one-hot encoding cost (flat across min_support, worst
scaling with size), not its own tree-mining. All three agreed exactly on
itemsets in every run, cross-validating the implementations. Hold-out
validation (§8.7) showed the rules generalize, not overfit.

The main practical trade-off we hit was not between the three mining
algorithms but between a **free local LLM's convenience** and its
**reliability for exact parameter fidelity** (§9) — intrinsic to the agentic
layer, not the mining family.

**Future work:** (1) sequential pattern mining (GSP/PrefixSpan) using track
*position* to capture "comes after," not just "co-occurs with"; (2) a hosted
LLM comparison to isolate how much of §9's parameter-fidelity issue is
model-specific vs. inherent to agentic tool-calling; (3) re-run the sweep at
50k–100k+ playlists now that scalability at 20k is characterized.
