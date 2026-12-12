"""Step 1: pick a reproducible random sample of MPD playlists.

The MPD is split into 1,000 files ("slices") of 1,000 playlists each.
Reading all 1,000 files (~32 GB) is slow, so we pick random slices with a
fixed seed, which gives a random sample of playlists spread over the dataset.

Output:
  data/sample/playlists.jsonl   one playlist per line (only the fields we use)
  results/sample_stats.json     quick numbers for the report

Usage:
  python src/sample_data.py                      # 20,000 playlists from data/raw
  python src/sample_data.py --n 50000 --raw D:/mpd/data
"""
import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

KEEP_PLAYLIST = ["pid", "name", "num_followers", "num_edits", "num_tracks",
                 "num_artists", "num_albums", "duration_ms", "modified_at"]
KEEP_TRACK = ["pos", "track_uri", "track_name", "artist_uri", "artist_name",
              "album_uri", "album_name", "duration_ms"]


def pick_slices(raw_dir: Path, n_playlists: int, seed: int) -> list[Path]:
    files = sorted(raw_dir.glob("mpd.slice.*.json"))
    if not files:
        sys.exit(f"No mpd.slice.*.json files found in {raw_dir}")
    n_slices = math.ceil(n_playlists / config.SLICE_SIZE)
    if n_slices > len(files):
        print(f"Only {len(files)} slices available, using all of them.")
        return files
    return sorted(random.Random(seed).sample(files, n_slices))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=config.RAW_DIR)
    ap.add_argument("--n", type=int, default=config.N_PLAYLISTS)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--out", type=Path, default=config.SAMPLE_DIR / "playlists.jsonl")
    args = ap.parse_args()

    slices = pick_slices(args.raw, args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    lengths, tracks, artists, written = [], set(), set(), 0
    with args.out.open("w", encoding="utf-8") as out:
        for f in slices:
            with f.open(encoding="utf-8") as fh:
                data = json.load(fh)
            for p in data["playlists"]:
                if written >= args.n:
                    break
                row = {k: p.get(k) for k in KEEP_PLAYLIST}
                row["tracks"] = [{k: t.get(k) for k in KEEP_TRACK} for t in p.get("tracks", [])]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                lengths.append(len(row["tracks"]))
                tracks.update(t["track_uri"] for t in row["tracks"])
                artists.update(t["artist_uri"] for t in row["tracks"])
            print(f"read {f.name}")

    stats = {
        "seed": args.seed,
        "slices_used": [f.name for f in slices],
        "playlists": written,
        "unique_tracks": len(tracks),
        "unique_artists": len(artists),
        "track_rows": sum(lengths),
        "avg_tracks_per_playlist": round(statistics.mean(lengths), 2),
        "median_tracks_per_playlist": statistics.median(lengths),
        "min_tracks": min(lengths),
        "max_tracks": max(lengths),
    }
    (config.RESULTS_DIR / "sample_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "slices_used"}, indent=2))
    print(f"Sample written to {args.out}")


if __name__ == "__main__":
    main()
