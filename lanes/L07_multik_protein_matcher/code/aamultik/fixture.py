"""Deterministic SYNTHETIC fixture (no project sequence in it).

24 invented protein families. Each family has an ancestor made of an N flank, a domain and a C flank; two
paralogue lineages (P1, P2) derive from it; each lineage has one copy in "haplotype" A and one in B.
  POS-orthologue                 Fxx_Pi_A  vs Fxx_Pi_B          (same lineage; the planted counterpart)
  POS-domain                     the two domain sequences of a POS-orthologue pair
  POS-truncated                  Fxx_P1_A  vs the first half of Fxx_P1_B     (every 4th family)
  NEG-wrong-paralogue            Fxx_Pi_A  vs Fxx_Pj_B, i != j   (homologous, not the counterpart; class HARD)
  NEG-wrong-paralogue-domain     the same on the domain sequences            (class HARD)
  NEG-shared-domain-architecture Fxx_P1_A  vs a chimera: the family domain inside unrelated flanks (class HARD)
  NEG-shuffled                   Fxx_Pi_A  vs residue-shuffled Fxx_Pi_B (same length and composition)
  NEG-shuffled-domain            the same on the domain sequences
  NEG-unrelated-lenmatched       Fxx_P1_A  vs the P1_B of the family of the same split closest in length
Difficult paralogues: families 12 and 24 have a recent duplicate (P2 = P1 at 97% identity); families 6 and 18
are one lineage with two IDENTICAL B copies (an exact tie is the expected, correct outcome there). Families 4, 12, 20 carry a
low-complexity run. Orthologue identity cycles over 0.98 / 0.95 / 0.90 / 0.85 / 0.80 / 0.70.
The six-frame cases use a separate family (SFX) that is not in the reference panel.

Everything is drawn with SplitMix64 from the seed of the settings: the same files on every machine.
"""
import os

from .rng import SplitMix64
from .settings import SETTINGS
from .calibrate import assign_family_splits
from . import sixframe

FIXTURE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixture")
FILES = dict(fasta="fixture_proteins.faa", reference_pairs="fixture_reference_pairs.tsv",
             candidates="fixture_candidates.tsv", queries="fixture_sixframe_queries.faa",
             dna="fixture_sixframe_windows.fa", sixframe_cases="fixture_sixframe_cases.tsv")

_AA = "ARNDCQEGHILKMFPSTWYV"
_W = (8, 5, 4, 5, 2, 4, 7, 7, 2, 5, 10, 6, 2, 4, 5, 8, 5, 1, 3, 7)     # rough composition, integer weights
_CUM = []
_acc = 0
for _x in _W:
    _acc += _x
    _CUM.append(_acc)
N_FAMILIES = 24
ORTH_ID = (0.98, 0.95, 0.90, 0.85, 0.80, 0.70)
PARA_ID = (0.75, 0.60, 0.50)


def rand_protein(n, rng):
    return "".join(rng.weighted(_AA, _CUM) for _ in range(n))


def mutate(seq, identity, rng, indel_rate=0.01):
    """dispersed substitutions (each residue changed with probability 1 - identity) and a few short indels"""
    out = []
    for c in seq:
        if rng.random() >= identity:
            n = rng.weighted(_AA, _CUM)
            while n == c:
                n = rng.weighted(_AA, _CUM)
            c = n
        r = rng.random()
        if r < indel_rate / 2:
            continue                                            # deletion of this residue
        out.append(c)
        if r > 1 - indel_rate / 2:
            out.append(rand_protein(rng.randint(1, 3), rng))    # insertion after it
    return "".join(out)


def shuffled(seq, rng):
    x = list(seq)
    rng.shuffle(x)
    return "".join(x)


def build(settings=None):
    """returns dict(seqs={id: seq}, meta={id: dict}, reference_pairs=[dict], candidates=[dict],
    sixframe=dict(queries, windows, cases))"""
    s = settings or SETTINGS
    seed = s["seed"]
    seqs, meta = {}, {}
    fams = ["F%02d" % (i + 1) for i in range(N_FAMILIES)]
    splits = assign_family_splits(fams, s)
    info = {}

    def add(sid, seq, fam, seq_type):
        seqs[sid] = seq
        meta[sid] = dict(family=fam, seq_type=seq_type)

    for i, fam in enumerate(fams):
        rng = SplitMix64(seed, "family", fam)
        n_part = rand_protein(rng.randint(40, 160), rng)
        dom = rand_protein(rng.randint(45, 90), rng)
        c_part = rand_protein(rng.randint(40, 160), rng)
        if i % 8 == 3:
            run = max(60, (len(n_part) + len(dom) + len(c_part)) // 2)     # about one third of the protein
            n_part = n_part[:20] + "Q" * (run // 2) + "SG" * (run // 4) + n_part[20:]
        anc = (n_part, dom, c_part)
        kind = "identical_B_copies" if i % 12 == 5 else ("recent_duplicate" if i % 12 == 11 else "standard")
        p_o, p_p = ORTH_ID[i % 6], PARA_ID[i % 3]
        lin1 = tuple(mutate(x, p_p ** 0.5, rng) for x in anc)
        if kind == "recent_duplicate":
            lin2 = tuple(mutate(x, 0.97, rng) for x in lin1)
        elif kind == "identical_B_copies":
            lin2 = lin1                       # one lineage; the B haplotype carries two identical copies of it
        else:
            lin2 = tuple(mutate(x, p_p ** 0.5, rng) for x in anc)
        copies = {}
        for name, lin in (("P1", lin1), ("P2", lin2)):
            for hap in ("A", "B"):
                copies[(name, hap)] = tuple(mutate(x, p_o ** 0.5, rng) for x in lin)
        if kind == "identical_B_copies":
            copies[("P2", "B")] = copies[("P1", "B")]
        for (name, hap), parts in sorted(copies.items()):
            add("%s_%s_%s" % (fam, name, hap), "".join(parts), fam, "protein")
            add("%s_%s_%s_dom" % (fam, name, hap), parts[1], fam, "domain")
        for name in ("P1", "P2"):
            add("%s_%s_B_shuf" % (fam, name), shuffled(seqs["%s_%s_B" % (fam, name)], rng), fam, "protein")
            add("%s_%s_B_dom_shuf" % (fam, name), shuffled(seqs["%s_%s_B_dom" % (fam, name)], rng), fam, "domain")
        if i % 4 == 0:
            full = seqs["%s_P1_B" % fam]
            add("%s_P1_B_trunc" % fam, full[:len(full) // 2], fam, "protein")
        if i % 4 == 1:
            add("%s_P1_chim" % fam, rand_protein(80, rng) + mutate(copies[("P1", "B")][1], 0.95, rng) + rand_protein(120, rng),
                fam, "protein")
        info[fam] = dict(kind=kind, orth_identity=p_o, para_identity=p_p, lowcomp=(i % 8 == 3))

    def closest_in_split(fam):
        same = [f for f in fams if f != fam and splits[f] == splits[fam]]
        L = len(seqs["%s_P1_A" % fam])
        return min(same, key=lambda f: (abs(len(seqs["%s_P1_B" % f]) - L), f))

    ref, cand = [], []

    def pair(a, b, label, cls, seq_type, evidence):
        ref.append(dict(pair_id="%s__%s" % (a, b), seq_a=a, seq_b=b, label=label, label_class=cls,
                        family_a=meta[a]["family"], family_b=meta[b]["family"], seq_type=seq_type, evidence=evidence))

    for fam in fams:
        k = info[fam]["kind"]
        for me, other in (("P1", "P2"), ("P2", "P1")):
            a = "%s_%s_A" % (fam, me)
            pair(a, "%s_%s_B" % (fam, me), "POS-orthologue", "POS", "protein", "synthetic: same planted lineage (%s)" % k)
            pair(a + "_dom", "%s_%s_B_dom" % (fam, me), "POS-domain", "POS", "domain", "synthetic: same planted lineage")
            pair(a, "%s_%s_B" % (fam, other), "NEG-wrong-paralogue", "HARD", "protein",
                 "synthetic: other planted lineage, homologous (%s)" % k)
            pair(a + "_dom", "%s_%s_B_dom" % (fam, other), "NEG-wrong-paralogue-domain", "HARD", "domain",
                 "synthetic: other planted lineage, homologous")
            pair(a, "%s_%s_B_shuf" % (fam, me), "NEG-shuffled", "NEG", "protein", "synthetic: residue-shuffled partner")
            pair(a + "_dom", "%s_%s_B_dom_shuf" % (fam, me), "NEG-shuffled-domain", "NEG", "domain",
                 "synthetic: residue-shuffled partner domain")
        if "%s_P1_B_trunc" % fam in seqs:
            pair("%s_P1_A" % fam, "%s_P1_B_trunc" % fam, "POS-truncated", "POS", "protein", "synthetic: first half of the counterpart")
        if "%s_P1_chim" % fam in seqs:
            pair("%s_P1_A" % fam, "%s_P1_chim" % fam, "NEG-shared-domain-architecture", "HARD", "protein",
                 "synthetic: family domain inside unrelated flanks")
        other = closest_in_split(fam)
        pair("%s_P1_A" % fam, "%s_P1_B" % other, "NEG-unrelated-lenmatched", "NEG", "protein",
             "synthetic: other family of the same split, closest length")
        for me in ("P1", "P2"):
            q = "%s_%s_A" % (fam, me)
            cs = ["%s_P1_B" % fam, "%s_P2_B" % fam, "%s_P1_B" % other]
            if "%s_P1_chim" % fam in seqs:
                cs.append("%s_P1_chim" % fam)
            for c in cs:
                cand.append(dict(query_id=q, candidate_id=c, family=fam, seq_type="protein",
                                 is_true=int(c == "%s_%s_B" % (fam, me)), family_kind=k))
    # one pair across two splits on purpose: it must be set aside as CROSS_SPLIT, never used
    fa = fams[0]
    fb = [f for f in fams if splits[f] != splits[fa]][0]
    pair("%s_P1_A" % fa, "%s_P1_B" % fb, "NEG-unrelated-crosssplit-example", "NEG", "protein",
         "synthetic: deliberately spans two splits")

    # ---- six-frame cases (family SFX, outside the reference panel) ------------------------------------------
    rng = SplitMix64(seed, "sixframe")
    anc = rand_protein(180, rng)
    q = mutate(anc, 0.97, rng, indel_rate=0.0)
    gene = mutate(anc, 0.97, rng, indel_rate=0.0)
    cds = sixframe.back_translate(gene, rng)

    def rand_dna(n):
        return "".join(rng.weighted("ACGT", (30, 50, 70, 100)) for _ in range(n))

    left, right = rand_dna(601), rand_dna(900)
    cut = 3 * 90
    stop = cds[:cut] + "TAA" + cds[cut + 3:]
    shift = cds[:cut] + cds[cut + 1:]
    windows = {
        "SFW_POS-forward": left + cds + right,
        "SFW_POS-reverse": sixframe.reverse_complement(left + cds + right),
        "SFW_POS-frameshift": left + shift + right,
        "SFW_POS-internal-stop": left + stop + right,
        "SFW_NEG-random-window": rand_dna(len(left) + len(cds) + len(right)),
    }
    L = len(left) + len(cds) + len(right)
    cases = [
        dict(case_id="POS-forward", query_id="SFX_query", window_id="SFW_POS-forward", planted_start0=len(left),
             planted_end0=len(left) + len(cds), planted_strand="+", expect="one + strand segment holds the copy"),
        dict(case_id="POS-reverse", query_id="SFX_query", window_id="SFW_POS-reverse", planted_start0=L - len(left) - len(cds),
             planted_end0=L - len(left), planted_strand="-", expect="one - strand segment holds the copy"),
        dict(case_id="POS-frameshift", query_id="SFX_query", window_id="SFW_POS-frameshift", planted_start0=len(left),
             planted_end0=len(left) + len(shift), planted_strand="+", expect="two frames; ALL_FRAMES stays high, best segment drops"),
        dict(case_id="POS-internal-stop", query_id="SFX_query", window_id="SFW_POS-internal-stop", planted_start0=len(left),
             planted_end0=len(left) + len(stop), planted_strand="+", expect="two segments of one frame; ALL_FRAMES stays high"),
        dict(case_id="NEG-random-window", query_id="SFX_query", window_id="SFW_NEG-random-window", planted_start0=-1,
             planted_end0=-1, planted_strand=".", expect="no segment with the copy"),
        dict(case_id="NEG-shuffled-decoy-query", query_id="SFX_query_shuf", window_id="SFW_POS-forward", planted_start0=-1,
             planted_end0=-1, planted_strand=".", expect="length-matched decoy protein: no segment"),
    ]
    queries = {"SFX_query": q, "SFX_query_shuf": shuffled(q, rng)}
    return dict(seqs=seqs, meta=meta, reference_pairs=ref, candidates=cand, families=info, splits=splits,
                sixframe=dict(queries=queries, windows=windows, cases=cases, planted_protein=gene))


def _fa(d, width=60):
    out = []
    for k in d:
        out.append(">" + k)
        out += [d[k][i:i + width] for i in range(0, len(d[k]), width)]
    return "\n".join(out) + "\n"


def _tsv(rows):
    cols = list(rows[0])
    return "\n".join(["\t".join(cols)] + ["\t".join(str(r[c]) for c in cols) for r in rows]) + "\n"


def render(settings=None):
    """file name -> text of every fixture file"""
    b = build(settings)
    return {FILES["fasta"]: _fa(b["seqs"]), FILES["reference_pairs"]: _tsv(b["reference_pairs"]),
            FILES["candidates"]: _tsv(b["candidates"]), FILES["queries"]: _fa(b["sixframe"]["queries"]),
            FILES["dna"]: _fa(b["sixframe"]["windows"]), FILES["sixframe_cases"]: _tsv(b["sixframe"]["cases"])}


def write(directory=None, settings=None):
    directory = directory or FIXTURE_DIR
    os.makedirs(directory, exist_ok=True)
    for name, text in render(settings).items():
        with open(os.path.join(directory, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return directory


def paths(directory=None):
    directory = directory or FIXTURE_DIR
    return {k: os.path.join(directory, v) for k, v in FILES.items()}
