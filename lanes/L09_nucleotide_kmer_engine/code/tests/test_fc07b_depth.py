"""Round F-C07b, work item C (+ control-set addition): K6-type depth estimator beside the K2-type k-mer estimate,
GC models, control sets, spanning reads. Synthetic placed reads only (nkmer.fixture_depth): TESTED, never VALIDATED.
Per-cell rule: every POS- cell of the stated range is checked alone (no pooling); NEG- cells alone.
"""
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nkmer  # noqa: E402
from nkmer import core, stream, regions, normalise  # noqa: E402
from nkmer.bamio import RecText  # noqa: E402
from nkmer.fixture_depth import ArrayWorld, write_fasta_with_fai, random_seq  # noqa: E402
from nkmer.readers import ReadPolicy  # noqa: E402

K = 31
TOL = 0.15          # stated tolerance of the synthetic recovery (fixture only)
CELLS = (1, 2, 5, 20, 200)
_S = {}


def tmpdir():
    if "tmp" not in _S:
        _S["tmp"] = tempfile.mkdtemp(prefix="nkmer_fc07b_depth_", dir=os.environ.get("TMP"))
    return _S["tmp"]


def tearDownModule():
    if "tmp" in _S:
        shutil.rmtree(_S["tmp"], ignore_errors=True)


def run_cell(cn, r, unit_gc=0.45, divergence=0.0, seed=1, gc_bias=True, store=None, read_source=None, recs=None, world=None):
    """One synthetic fish: ONE pass gives the k-mer counts and the depth counts; returns both estimates."""
    w = world or ArrayWorld(tmpdir(), seed=1000 + r * 7 + int(unit_gc * 100), r_reference=r, unit_gc=unit_gc, controls_per_block=20)
    if recs is None:
        recs = w.sample(cn, depth=20.0, divergence=divergence, seed=seed, gc_bias=gc_bias)
    tw, mult, pos = w.unit_words(K)
    cw = w.control_words(K, every=3)              # k-mer side: the words of every third control window
    iv = nkmer.DepthIntervals([w.target], w.controls, w.reference, control_set_name="genome_windows")
    src = stream.ListSource(recs, f"cell|cn{cn}|r{r}|{seed}", read_source or "full")
    acc = nkmer.DepthAccumulator(iv, store_path=store, source_id=src.source_id, read_source=src.read_source)
    pol = ReadPolicy()
    res = nkmer.scan_records(src, K, np.concatenate([tw, cw]), [pol], observers=[acc])
    c = res["counts"][pol]
    words = pd.DataFrame(dict(kmer_int=tw, word_class="ARRAY", multiplicity=mult, pos0=pos))
    km, kdiag, ksup = nkmer.panel_dosage(words, c[:tw.size], {"genome_words": (core.gc_count(cw, K), c[tw.size:])}, K,
                                         units={"ARRAY": (float(r), "unit")}, sample=f"cn{cn}", read_source=src.read_source)
    dp, wt, ddiag = nkmer.estimate_depth(acc, sample=f"cn{cn}")
    return dict(world=w, recs=recs, kmer=km, depth=dp, kdiag=kdiag, ddiag=ddiag, ksup=ksup, acc=acc, src=src, windows=wt, iv=iv,
                counts=c, tw=tw, cw=cw)


def kv(o, estimator="ratio_of_sums"):
    return float(o["kmer"].set_index("estimator").loc[estimator, "estimate"])


def dv(o, mapq="MAPQ0_included", col="estimate"):
    return float(o["depth"].set_index("mapq_policy").loc[mapq, col])


class TestDepthAndKmerRecoveryPerCell(unittest.TestCase):
    def test_POS_planted_copy_number_is_recovered_in_every_cell(self):
        rows = []
        for cn in CELLS:
            t0 = time.time()
            o = run_cell(cn, cn)
            rows.append(dict(cell=f"POS-CN{cn}", depth_mapq0_in=dv(o), depth_mapq0_out=dv(o, "MAPQ0_excluded"), kmer=kv(o),
                             kmer_region_balanced=kv(o, "region_balanced_median"), boot_sd=dv(o, col="boot_sd"),
                             seconds=round(time.time() - t0, 1), n_reads=len(o["recs"])))
            for name in ("depth_mapq0_in", "kmer", "kmer_region_balanced"):
                self.assertLess(abs(rows[-1][name] - cn) / cn, TOL, f"cell POS-CN{cn}: {name} = {rows[-1][name]:.3f}")
            self.assertTrue(np.isfinite(rows[-1]["boot_sd"]) and rows[-1]["boot_sd"] < 0.1 * cn + 0.1, rows[-1])
            if cn == 1:      # a unique locus: MAPQ 0 excluded changes nothing
                self.assertLess(abs(rows[-1]["depth_mapq0_out"] - 1), TOL)
            if cn >= 5:      # identical tandem copies: the mapper cannot choose, MAPQ 0 excluded loses the array
                self.assertLess(rows[-1]["depth_mapq0_out"], 0.2 * cn, f"cell POS-CN{cn}")
        _S["cells"] = pd.DataFrame(rows)
        print("\n" + _S["cells"].round(3).to_string(index=False))


if __name__ == "__main__":
    unittest.main()
