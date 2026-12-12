"""Step 3: the three frequent-itemset algorithms + rule generation.

All three return the SAME format (a DataFrame with columns `support`, `itemsets`)
so their outputs can be compared directly, and rules are generated the same way.

  Apriori    (mlxtend)  level-wise, candidate generation + Apriori pruning
  FP-Growth  (mlxtend)  builds an FP-tree, mines it recursively, no candidates
  Eclat      (ours)     depth-first search on vertical tidsets (item -> playlist IDs)
"""
import time
import tracemalloc

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


# ------------------------------------------------------------------ encoding
def one_hot(transactions):
    """Horizontal layout for Apriori/FP-Growth: rows = playlists, columns = items,
    True if the playlist contains the item. Sparse, because ~99.9% of cells are False."""
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions, sparse=True)
    return pd.DataFrame.sparse.from_spmatrix(arr, columns=te.columns_)


# ------------------------------------------------------------------ Eclat
def eclat(transactions, min_support: float, max_len: int | None = None):
    """Eclat = Equivalence CLAss Transformation.

    1. Vertical layout: tidset[item] = set of playlist indices containing the item.
    2. support(X ∪ Y) = |tidset(X) ∩ tidset(Y)| / N   (no data scan needed)
    3. Depth-first: extend a prefix with every later item, keep it only if
       still frequent (same Apriori property: infrequent prefix -> stop)."""
    n = len(transactions)
    min_count = min_support * n

    tidsets = {}
    for tid, t in enumerate(transactions):
        for item in t:
            tidsets.setdefault(item, set()).add(tid)
    # frequent single items, sorted by support (ascending -> smaller intersections first)
    items = sorted(((i, s) for i, s in tidsets.items() if len(s) >= min_count),
                   key=lambda x: len(x[1]))

    results = []

    def dfs(prefix, prefix_tids, candidates):
        for k, (item, tids) in enumerate(candidates):
            new_tids = prefix_tids & tids if prefix else tids
            if len(new_tids) < min_count:
                continue
            itemset = prefix + [item]
            results.append((len(new_tids) / n, frozenset(itemset)))
            if max_len is None or len(itemset) < max_len:
                dfs(itemset, new_tids, candidates[k + 1:])

    dfs([], None, items)
    return pd.DataFrame(results, columns=["support", "itemsets"])


# ------------------------------------------------------------------ common runner
ALGORITHMS = ["apriori", "fpgrowth", "eclat"]


def mine(transactions, algorithm: str, min_support: float, max_len: int | None = None):
    """Run one algorithm and measure it. Encoding time is included for
    Apriori/FP-Growth and tidset building for Eclat, so the comparison is fair."""
    tracemalloc.start()
    t0 = time.perf_counter()
    if algorithm == "eclat":
        freq = eclat(transactions, min_support, max_len)
    else:
        X = one_hot(transactions)
        fn = apriori if algorithm == "apriori" else fpgrowth
        kw = {"low_memory": True} if algorithm == "apriori" else {}  # avoids 10 GB peaks
        freq = fn(X, min_support=min_support, use_colnames=True, max_len=max_len, **kw)
    runtime = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return freq, {"algorithm": algorithm, "min_support": min_support,
                  "transactions": len(transactions),
                  "frequent_itemsets": len(freq),
                  "max_itemset_size": int(freq["itemsets"].map(len).max()) if len(freq) else 0,
                  "runtime_s": round(runtime, 3),
                  "peak_memory_mb": round(peak / 2**20, 1)}


def make_rules(freq: pd.DataFrame, n_transactions: int, min_confidence: float = 0.3,
               min_lift: float = 1.0):
    """Association rules A => C with support, confidence, lift."""
    if len(freq) == 0:
        return pd.DataFrame()
    rules = association_rules(freq, num_itemsets=n_transactions,
                              metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift]
    return rules[["antecedents", "consequents", "support", "confidence", "lift"]] \
        .sort_values("lift", ascending=False).reset_index(drop=True)


def same_result(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Correctness check: do two algorithms find exactly the same itemsets?"""
    return set(a["itemsets"]) == set(b["itemsets"])


if __name__ == "__main__":
    # quick demo: python src/algorithms.py [track|artist] [min_support]
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    from preprocess import load
    level = sys.argv[1] if len(sys.argv) > 1 else "artist"
    ms = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    tx = load(f"tx_{level}_clean.pkl")
    outs = {}
    for algo in ALGORITHMS:
        outs[algo], stats = mine(tx, algo, ms)
        print(stats)
    print("same itemsets in all three:",
          same_result(outs["apriori"], outs["fpgrowth"]) and same_result(outs["apriori"], outs["eclat"]))
    rules = make_rules(outs["fpgrowth"], len(tx))
    print(len(rules), "rules; top 5 by lift:")
    print(rules.head().to_string())
