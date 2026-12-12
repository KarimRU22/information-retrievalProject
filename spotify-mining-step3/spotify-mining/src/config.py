"""Shared settings for the whole project. Change values here, not inside scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # put the mpd.slice.*.json files here
SAMPLE_DIR = ROOT / "data" / "sample"    # our sampled playlists go here
RESULTS_DIR = ROOT / "results"           # stats, rules, charts, logs

SEED = 42                # fixed seed -> the same sample every run (reproducible)
N_PLAYLISTS = 20_000     # main sample size (see README for why)
SLICE_SIZE = 1_000       # every MPD slice file holds 1,000 playlists
