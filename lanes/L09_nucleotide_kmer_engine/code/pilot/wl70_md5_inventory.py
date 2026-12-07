"""md5 of the scripts, the inputs read and the outputs written by lane WL70 -> MD5_INVENTORY_2026-12-07_v2.tsv (lane folder; v2 outputs. The v1 inventory MD5_INVENTORY_2026-12-07.tsv is kept for RESULTS\ and out\).
Per-fish inputs: estimates.tsv, gate.tsv, RUN_META.json and the 8 count arrays of each of the 56 stores."""
import glob
import hashlib
import os
import sys

LANE = r"D:\_WL_KWeave_engine_gate_C11_C19_2026-12-07"
sys.path.insert(0, os.path.join(LANE, "code_base", "pilot"))
import wl70_gate_c11_c19 as W  # noqa: E402


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


rows = []


def add(role, p):
    if os.path.exists(p):
        rows.append((role, p, os.path.getsize(p), md5(p)))
    else:
        rows.append((role, p, -1, "not found"))


for p in ("nkmer/gate_controls.py", "pilot/wl70_gate_c11_c19.py", "pilot/c19_f1_longread_pass.py", "pilot/wl70_md5_inventory.py",
          "tests/test_wl70_c11_c19.py", "nkmer/result_state.py", "tests/test_wl70_result_state.py", "nkmer/gate.py", "nkmer/validation.py", "nkmer/panel.py", "nkmer/depth.py"):
    add("script (new)" if "wl70" in p or "gate_controls" in p or "c19" in p else "script (engine copy, unchanged)", os.path.join(LANE, "code_base", *p.split("/")))
for p in (W.PARITY_TSV, W.K6_TSV, W.BUSCO_RECORD, W.U1B_TSV, W.W25_DEPTH_TSV, os.path.join(W.PANELS, "PANELS_manifest.json"),
          os.path.join(W.PANELS, "WORD_ROLES.pkl"), os.path.join(W.PANELS, "UNION_words.npy")):
    add("input (shared)", p)
for fid in W.FAMILIES:
    for f in ("marker_candidates.tsv", "marker_copy_incidence.tsv", "targets.tsv", "target_resolution.tsv", "run_manifest.json"):
        add("input (family catalogue)", os.path.join(W.PANELS, fid, f))
T = W.fish_table()
for f in sorted(glob.glob(os.path.join(LANE, "out", "fish", "*", "C14_POS_composite_spikes.tsv"))):
    add("input (v1 C14 table whose cell values v2 reads)", f)
for r in T.itertuples():
    for f in ["estimates.tsv", "gate.tsv", "RUN_META.json"] + [f"counts_{g}_q{q}.npy" for g in ("N_lo", "N_hi", "D_lo", "D_hi") for q in (0, 20)]:
        add(f"input (fish store {r.store})", os.path.join(r.folder, f))
for p in sorted(glob.glob(os.path.join(LANE, "RESULTS_v2", "*"))) + sorted(glob.glob(os.path.join(LANE, "out_v2", "reference_side", "*"))) \
        + sorted(glob.glob(os.path.join(LANE, "out", "C19", "*"))) + sorted(glob.glob(os.path.join(LANE, "out_v2", "*.tsv"))) \
        + sorted(glob.glob(os.path.join(LANE, "out_v2", "fish", "*", "*"))) + sorted(glob.glob(os.path.join(LANE, "logs", "*"))):
    add("output", p)
out = os.path.join(LANE, "MD5_INVENTORY_2026-12-07_v2.tsv")
with open(out, "w", newline="\n", encoding="utf-8") as fh:
    fh.write("role\tpath\tbytes\tmd5\n")
    for r in rows:
        fh.write("\t".join(map(str, r)) + "\n")
print(len(rows), "files;", sum(1 for r in rows if r[3] == "not found"), "not found;", out)
