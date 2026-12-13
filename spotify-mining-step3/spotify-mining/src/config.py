"""Shared settings for the whole project. Change values here, not inside scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # put the mpd.slice.*.json files here
SAMPLE_DIR = ROOT / "data" / "sample"    # our sampled playlists go here
RESULTS_DIR = ROOT / "results"           # stats, rules, charts, logs

SEED = 42                # fixed seed -> the same sample every run (reproducible)
N_PLAYLISTS = 20_000     # main sample size (see README for why)
SLICE_SIZE = 1_000       # every MPD slice file holds 1,000 playlists

# workflow settings that are not chosen by the LLM (change them here)
TEST_FRACTION = 0.15     # share of playlists kept aside as the hold-out test set (Agent 2)
IQR_K = 1.5              # IQR multiplier for playlist-length outliers (Agent 4)
MIN_ITEM_COUNT = 5       # items in fewer playlists than this are "extremely rare" (Agent 4)
TOP_N_RULES = 10         # top rules by lift checked on the hold-out set (Agent 6)
