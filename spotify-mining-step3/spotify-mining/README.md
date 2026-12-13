# Mining Spotify Playlists with Association Rules (BLM3120)

A multi-agent (smolagents) application: a main agent and 6 task agents run a
data-science workflow on the Spotify Million Playlist Dataset and compare
Apriori, FP-Growth and Eclat.

## Setup (once)
```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:7b               # local LLM, served on http://localhost:11434
```
Copy the `mpd.slice.*.json` files into `data/raw/`. The MPD is for academic,
non-commercial use: `data/` is in `.gitignore`.

## Run
| What | Command |
|---|---|
| GUI (3 screens) | `streamlit run app/main.py` |
| Agents from the terminal (asks approvals with y/N, then follow-ups) | `python src/agents.py "your request"` |
| Performance analysis (sizes, min_support, outliers, significance) | `python src/experiments.py` |
| Save all charts to `report/figures/` | `python src/plots.py` |

## Files
- `src/config.py` paths, seed, sample size
- `src/sample_data.py` step 1: reproducible random sample of playlists
- `src/preprocess.py` step 2: transform, filter, split, transactions, outliers
- `src/algorithms.py` step 3: Apriori, FP-Growth, Eclat, rules, hold-out check
- `src/tools.py` the agents' tools (one or two per task agent)
- `src/agents.py` step 4: main agent + 6 task agents, logging, approvals
- `src/experiments.py`, `src/plots.py` step 5: performance analysis and charts
- `app/main.py`, `app/controller.py` Streamlit GUI
- `results/` agent reports (`agent*_report.json`), `llm_log.jsonl` (every LLM call),
  `messages_log.jsonl` (start messages and reports), `final_summary.md`, `experiments.json`
- The report (`report/report.tex`, built with pdflatex) is in the zip we submitted, not in this repo.
