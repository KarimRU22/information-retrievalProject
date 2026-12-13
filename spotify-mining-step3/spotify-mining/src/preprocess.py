"""Step 2: data tools (proposal parts 1-4).

Each function returns (data, summary). `summary` is a small dict of counts:
that is the ONLY thing the LLM agents will see later (never the raw data).

  1. transform()            JSON lines  -> flat table, one row per (playlist, track)
  2. filter_records()       drop invalid rows, duplicates, playlists < 2 tracks
     split_playlists()      train / hold-out test split of playlists
  3. build_transactions()   one transaction (set of items) per playlist
  4. remove_outliers()      IQR on playlist length + drop very rare items

Run all four:  python src/preprocess.py
"""
import json
import pickle
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

PROCESSED_DIR = config.ROOT / "data" / "processed"


# ---------------------------------------------------------------- 1. transformation
TEXT_COLS = ["playlist_name", "track_uri", "track_name", "artist_uri", "artist_name", "album_uri"]
INT_COLS = ["pid", "num_followers", "pos", "duration_ms"]


def transform(sample_path: Path = config.SAMPLE_DIR / "playlists.jsonl"):
    """Flatten nested JSON (playlist -> list of tracks) into a uniform table:
    one row per (playlist, track), fixed column types, trimmed text,
    lower-cased playlist names, and an explicit count of missing values."""
    rows, n_records, playlist_fields, track_fields = [], 0, set(), set()
    with open(sample_path, encoding="utf-8") as fh:
        for line in fh:
            p = json.loads(line)
            n_records += 1
            playlist_fields.update(k for k in p if k != "tracks")
            base = {"pid": p.get("pid"), "playlist_name": p.get("name"),
                    "num_followers": p.get("num_followers")}
            for t in p.get("tracks") or []:
                track_fields.update(t)
                rows.append({**base, "pos": t.get("pos"),
                             "track_uri": t.get("track_uri"), "track_name": t.get("track_name"),
                             "artist_uri": t.get("artist_uri"), "artist_name": t.get("artist_name"),
                             "album_uri": t.get("album_uri"), "duration_ms": t.get("duration_ms")})
            if not p.get("tracks"):  # keep empty playlists visible so filtering can count them
                rows.append(base)
    df = pd.DataFrame(rows, columns=INT_COLS[:2] + ["playlist_name", "pos", "track_uri", "track_name",
                                                    "artist_uri", "artist_name", "album_uri", "duration_ms"])
    # uniform types and formats
    for c in INT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in TEXT_COLS:
        df[c] = df[c].astype("string").str.strip().replace("", pd.NA)
    df["playlist_name"] = df["playlist_name"].str.lower()

    summary = {
        "before": {"records": n_records, "record_type": "playlist (nested JSON)",
                   "playlist_features": len(playlist_fields),
                   "track_features_per_nested_track": len(track_fields)},
        "after": {"records": len(df), "record_type": "playlist-track row",
                  "features": df.shape[1], "columns": list(df.columns),
                  "missing_values": {c: int(v) for c, v in df.isna().sum().items() if v}},
        "playlists": int(df["pid"].nunique()),
        "unique_tracks": int(df["track_uri"].nunique()),
        "unique_artists": int(df["artist_uri"].nunique()),
    }
    return df, summary


# ---------------------------------------------------------------- 2. filtering
def filter_records(df: pd.DataFrame):
    """Remove invalid, duplicate and irrelevant rows.
       invalid    : no track or artist ID (cannot become an item)
       duplicate  : the same track twice in one playlist (a transaction is a SET)
       irrelevant : playlists with fewer than 2 distinct tracks (cannot form any rule)"""
    before_rows, before_pl = len(df), df["pid"].nunique()

    missing = df["track_uri"].isna() | df["artist_uri"].isna()
    df = df[~missing]
    dup = df.duplicated(subset=["pid", "track_uri"])
    df = df[~dup]
    sizes = df.groupby("pid")["track_uri"].transform("size")
    small = sizes < 2
    small_playlists = int(df.loc[small, "pid"].nunique())
    df = df[~small]

    summary = {"rows_before": before_rows, "rows_after": len(df),
               "invalid_rows_missing_id": int(missing.sum()),
               "duplicate_track_rows": int(dup.sum()),
               "irrelevant_playlists_under_2_tracks": small_playlists,
               "playlists_before": int(before_pl),
               "playlists_after": int(df["pid"].nunique())}
    return df.reset_index(drop=True), summary


def split_playlists(df: pd.DataFrame, test_fraction: float = 0.15, seed: int = config.SEED):
    """Random playlist-level hold-out split -> (train_pids, test_pids)."""
    pids = sorted(df["pid"].unique().tolist())
    random.Random(seed).shuffle(pids)
    n_test = max(1, int(len(pids) * test_fraction))
    return set(pids[n_test:]), set(pids[:n_test])


# ---------------------------------------------------------------- 3. feature extraction
def build_transactions(df: pd.DataFrame, level: str = "track"):
    """level='track'  -> items are track URIs
       level='artist' -> items are artist URIs (denser, fewer unique items)"""
    col = {"track": "track_uri", "artist": "artist_uri"}[level]
    grouped = df.groupby("pid")[col].apply(lambda s: sorted(set(s)))
    transactions = grouped.tolist()
    lengths = grouped.str.len()
    summary = {"level": level, "transactions": len(transactions),
               "unique_items": int(df[col].nunique()),
               "avg_items": round(float(lengths.mean()), 2),
               "median_items": float(lengths.median()),
               "max_items": int(lengths.max())}
    return transactions, summary


# ---------------------------------------------------------------- 4. outlier detection
def remove_outliers(transactions: list, iqr_k: float = 1.5, min_item_count: int = 5):
    """(a) playlists whose length is outside [Q1 - k*IQR, Q3 + k*IQR]
       (b) items that appear in fewer than `min_item_count` playlists.
       An item that rare can never reach our minimum support, so dropping it
       changes no result but makes every algorithm faster."""
    lengths = pd.Series([len(t) for t in transactions])
    q1, q3 = lengths.quantile(0.25), lengths.quantile(0.75)
    iqr = q3 - q1
    low, high = max(1.0, q1 - iqr_k * iqr), q3 + iqr_k * iqr
    kept = [t for t in transactions if low <= len(t) <= high]

    counts = pd.Series([i for t in kept for i in t]).value_counts()
    common = set(counts[counts >= min_item_count].index)
    cleaned = [[i for i in t if i in common] for t in kept]
    cleaned = [t for t in cleaned if len(t) >= 2]   # a 0/1-item basket can't form a rule

    summary = {"method": f"IQR rule on playlist length (k={iqr_k}) + items in fewer than "
                         f"{min_item_count} playlists",
               "q1": float(q1), "q3": float(q3), "iqr": float(iqr),
               "length_bounds": [float(low), float(high)],
               "playlists_before": len(transactions),
               "length_outlier_playlists": len(transactions) - len(kept),
               "rare_items": int((counts < min_item_count).sum()),
               "items_kept": len(common),
               "playlists_after": len(cleaned)}
    return cleaned, summary


# ---------------------------------------------------------------- helpers
def save(obj, name: str):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / name, "wb") as fh:
        pickle.dump(obj, fh)


def load(name: str):
    with open(PROCESSED_DIR / name, "rb") as fh:
        return pickle.load(fh)


def main(sample_path=config.SAMPLE_DIR / "playlists.jsonl"):
    report = {}
    df, report["transform"] = transform(sample_path)
    df, report["filter"] = filter_records(df)
    save(df[["pid", "track_uri", "track_name", "artist_uri", "artist_name"]]
         .drop_duplicates(["track_uri"]).set_index("track_uri"), "track_lookup.pkl")
    for level in ("track", "artist"):
        tx, report[f"transactions_{level}"] = build_transactions(df, level)
        save(tx, f"tx_{level}_raw.pkl")             # "without outlier removal"
        clean, report[f"outliers_{level}"] = remove_outliers(tx)
        save(clean, f"tx_{level}_clean.pkl")        # "with outlier removal"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "preprocess_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.SAMPLE_DIR / "playlists.jsonl")
