"""NEG- shuffled-component control with 10,000 shuffles per cell (coordinator decision 2026-11-30: per-cell rule as written, rate <= 0.05,
no Monte Carlo margin). Each shuffle tested with 999 permutations (as in fc07d). Writes NEG_shuffled_CC_10k_2026-12-01.tsv and adds the
column NEG_control_support to the tests table (CC tests of a failing word class = 'not supported by the NEG- control'; no test dropped).
Run: python fc07d_neg10k.py (no arguments)."""
import os
import time

import numpy as np
import pandas as pd

import fc07d_cohort_by_cc_inversion as M

N_SHUF, N_PERM = 10000, 999


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    t0 = time.time()
    E, fams, inv = M.load_inputs()
    ov = M.overlap_table(fams, inv)
    fish = sorted(E["sample"].unique())
    FT, _ = M.fish_table(fish, ov)
    ft = FT.set_index("sample")
    prim = E[(E.policy == M.ORIG) & (E.control_set == M.PRIMARY_CS)].pivot_table(index="sample", columns="target", values="estimate").reindex(fish)
    innet = ft.network_component != "not in network"
    rng = np.random.default_rng(20261130)
    rows = []
    for tgt in prim.columns:
        x = prim[tgt][innet].to_numpy()
        labs = ft.network_component[innet].to_numpy()
        hits = 0
        for _ in range(N_SHUF):
            _, p = M.perm_kw(x, rng.permutation(labs), b=N_PERM, rng=rng)
            hits += p < 0.05
        lo, hi = wilson(hits, N_SHUF)
        rate = hits / N_SHUF
        rows.append(dict(cell=f"NEG- shuffled CC labels | {tgt}", target=tgt, shuffles=N_SHUF, permutations_each=N_PERM, n_P_lt_0_05=hits,
                         rate_P_lt_0_05=rate, wilson95_lo=round(lo, 4), wilson95_hi=round(hi, 4),
                         verdict="PASS" if rate <= 0.05 else "FAIL"))
        print(rows[-1], round(time.time() - t0), flush=True)
    NEG = pd.DataFrame(rows)
    kw = dict(sep="\t", index=False, lineterminator="\n")
    NEG.to_csv(os.path.join(M.RESULTS, f"NEG_shuffled_CC_10k_{M.DATE}.tsv"), **kw)
    tp = os.path.join(M.RESULTS, f"TESTS_cohort_copy_number_by_CC_inversion_{M.DATE}.tsv")
    T = pd.read_csv(tp, sep="\t")
    fail = set(NEG[NEG.verdict == "FAIL"].target)
    T["NEG_control_support"] = [
        ("not supported by the NEG- control (shuffled-CC rate > 0.05 at 10,000 shuffles)" if r.target in fail else "NEG- control PASS (10,000 shuffles)")
        if str(r.test).startswith("CC") else "not applicable (NEG- control is for CC labels)" for r in T.itertuples()]
    T.to_csv(tp, **kw)
    print("done", round(time.time() - t0), "s; failing:", sorted(fail))


if __name__ == "__main__":
    main()
