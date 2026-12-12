# Mining Spotify Playlists with Association Rules (BLM3120)

## Setup (once)
```
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

## Step 1: data sample
1. Copy the `mpd.slice.*.json` files into `data/raw/`.
2. Run `python src/sample_data.py` (20,000 playlists, seed 42).
   Bigger sample: `python src/sample_data.py --n 50000`.
3. Output: `data/sample/playlists.jsonl` and `results/sample_stats.json`.

The MPD is for academic, non-commercial use: never commit `data/` to a public repo
(it's already in `.gitignore`).

## Folders
- `src/`      pipeline code (data tools, algorithms, agents)
- `app/`      Streamlit GUI
- `results/`  stats, rules, charts, LLM logs
- `report/`   report drafts and figures

## Step 2: preprocessing (transformation, filtering, transactions, outliers)
`python src/preprocess.py`
Writes `data/processed/tx_{track,artist}_{raw,clean}.pkl` (raw = without outlier
removal, clean = with) and `results/preprocess_report.json`.

## Step 3: the three algorithms
`python src/algorithms.py artist 0.05`   (level, min_support)
`python src/algorithms.py track 0.01`
Prints runtime / peak memory per algorithm, checks all three find identical
itemsets, and shows the top rules by lift.
