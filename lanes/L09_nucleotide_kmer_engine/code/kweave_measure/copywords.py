"""Per-copy word tables (port of lane WL73 phase 3, wl73c: which assembled copies carry their words in which individual).

For every copy and individual, copy-specific words and words the copy shares with other copies are reported apart
(never pooled): number of words, number found (count >= min_count), share found, and the ratio-of-sums dosage
(sum count / sum expected; expected = word multiplicity in the copy set x the individual's GC-matched control depth for
that word, as written by `nkmer dosage` or given by the user). Testability: a word whose expected count is under
`min_expected` cannot show its absence; a copy whose expected count at half dosage is under `min_expected_obs` is
NOT_TESTABLE, never 'not found'. 'not found' means reference words not observed, never a deletion. Ids only: copies
and words are joined by id, never by name.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WORD_CLASSES = ("copy_specific", "shared")


def copy_word_table(incidence: pd.DataFrame, counts: pd.DataFrame, min_count=1, min_expected_obs=30.0, cut=0.25):
    """incidence: word, copy[, mult] (a word on one copy = copy_specific, on several = shared);
    counts: sample, word, count, expected. Returns one row per copy x sample x word class."""
    inc = incidence.copy()
    inc["word"] = inc["word"].astype(str)
    inc["copy"] = inc["copy"].astype(str)
    ncopy = inc.groupby("word")["copy"].nunique()
    inc["word_class"] = np.where(inc["word"].map(ncopy) == 1, "copy_specific", "shared")
    c = counts.copy()
    c["word"] = c["word"].astype(str)
    c["sample"] = c["sample"].astype(str)
    unknown = set(c["word"]) - set(inc["word"])
    m = inc.merge(c, on="word", how="left")
    rows = []
    for (cp, wc), d in inc.groupby(["copy", "word_class"]):
        dm = m[(m["copy"] == cp) & (m.word_class == wc)]
        for s, x in dm.dropna(subset=["sample"]).groupby("sample"):
            cnt = x["count"].astype(float)
            exp = x["expected"].astype(float)
            n = len(d)
            seen = int((cnt >= min_count).sum())
            dos = cnt.sum() / exp.sum() if exp.sum() > 0 else np.nan
            half = 0.5 * exp.sum()
            if not np.isfinite(dos) or half < min_expected_obs:
                state = "NOT_TESTABLE"
                why = f"expected count at half dosage {half:.3g} < {min_expected_obs:g}" if np.isfinite(half) else "no expected depth"
            elif seen == 0:
                state, why = "NOT_FOUND", "no word of the class observed (reference words not observed; never a deletion call)"
            elif dos < cut:
                state, why = "LOW_SIGNAL", f"dosage under {cut:g}"
            else:
                state, why = "FOUND", ""
            rows.append(dict(copy=cp, sample=s, word_class=wc, n_words=n, n_words_counted=int(x["count"].notna().sum()),
                             n_words_found=seen, share_found=seen / n if n else np.nan, count_sum=float(cnt.sum()),
                             expected_sum=float(exp.sum()), dosage=dos, expected_obs_at_half=half, state=state, state_reason=why))
    out = pd.DataFrame(rows)
    return out, sorted(unknown)
