"""Gene-rank neighbourhoods, the three measures, the classes, the controls and the threshold calibration.

Definitions (all in gene-rank coordinates; rank = position of a gene among the protein-coding genes of its
chromosome, ordered by start, end, id):
  window          the W genes on each side of the focal gene (fewer at a chromosome end), focal gene excluded.
  partner         the one-to-one partner of a gene (a gene outside the one-to-one catalogue has none).
  shared          a neighbour of the Gar gene is shared when its partner lies in the window of the Mac gene
                  (same chromosome, within W ranks). The count is the same seen from either genome.
  n_partner_a/b   neighbours that HAVE a partner, in genome a (Gar) and b (Mac): the denominators.
  shared_frac     shared / max(n_partner_a, n_partner_b)   (both flanks of both genomes count).
  order           longest chain of shared neighbours whose ranks rise together (forward) or in opposite
                  sense (reversed); order_frac = longest chain / shared; needs >= 2 shared neighbours.
  block_direction forward / reversed when one sense has the longer chain and order_frac >= order_min;
                  mixed otherwise; undetermined with fewer than 2 shared neighbours.
  side            with the focal pair as pivot: a neighbour upstream of the Gar gene should be upstream of the
                  Mac gene in a forward block and downstream in a reversed block; side_frac = share that is.
  orientation     rel = strand(neighbour) x strand(its partner): +1 same, -1 opposite. A forward block expects
                  +1, a reversed block expects -1 for every gene. orient_agree_direction = share of shared
                  neighbours with the expected rel; orient_agree_focal = share with the same rel as the focal pair.
Classes per window: unresolved (fewer than min_partner neighbours with a partner on either side: never called
discordant), supported (shared >= min_shared and shared_frac >= threshold), discordant (otherwise).
The threshold is chosen from NEG- controls (see calibrate) and is a PROPOSAL for the author.
"""
import numpy as np

SETTINGS = {
    "windows": (3, 5, 10),              # spec 08 v1.1 addendum
    "min_partner": 2,                   # PROPOSAL: fewer neighbours with a partner (either genome) = unresolved
    "min_shared": 2,                    # PROPOSAL: a supported pair has at least this many shared neighbours
    "order_min": 0.75,                  # PROPOSAL: order_frac below this = mixed block
    "target_false_support": 0.01,       # PROPOSAL: largest accepted share of NEG- pairs called supported
    "threshold_grid": tuple(round(0.05 * i, 2) for i in range(1, 21)),
    "shift_ranks": (1, 2, 3, 5, 10, 20, 50),
    "pos_block_min_anchors": 50,        # PROPOSAL: POS- = anchors of GENESPACE blocks with at least this many anchors
    "corresponding_min_share": 0.05,    # PROPOSAL: a Mac chromosome holding >= 5% of a Gar chromosome's pairs corresponds to it
    "seed": 20261129,
}


class Genome:
    """Protein-coding genes of one haplotype in chromosome-wide rank order.
    records: iterable of dict(id, chrom, start, end, strand ('+' / '-'), og (orthogroup id or ''))."""

    def __init__(self, records):
        recs = sorted(records, key=lambda r: (r["chrom"], r["start"], r["end"], r["id"]))
        self.ids = [r["id"] for r in recs]
        self.index = {g: i for i, g in enumerate(self.ids)}
        if len(self.index) != len(self.ids):
            raise ValueError("duplicate gene id")
        self.chrom = [r["chrom"] for r in recs]
        self.start = [int(r["start"]) for r in recs]
        self.end = [int(r["end"]) for r in recs]
        self.strand = [1 if r["strand"] == "+" else -1 for r in recs]
        self.og = [r.get("og", "") or "" for r in recs]
        self.lo, self.hi = [0] * len(recs), [0] * len(recs)      # first index and one-past-last index of the gene's chromosome
        i = 0
        while i < len(recs):
            j = i
            while j < len(recs) and self.chrom[j] == self.chrom[i]:
                j += 1
            for k in range(i, j):
                self.lo[k], self.hi[k] = i, j
            i = j

    def __len__(self):
        return len(self.ids)

    def rank(self, i):
        return i - self.lo[i]

    def window(self, i, W):
        return max(self.lo[i], i - W), min(self.hi[i], i + W + 1)

    def permuted(self, rng):
        """NEG- control genome: gene order shuffled within every chromosome (coordinates follow the new order)"""
        recs, i = [], 0
        while i < len(self.ids):
            lo, hi = self.lo[i], self.hi[i]
            order = list(range(lo, hi))
            rng.shuffle(order)
            for slot, src in zip(range(lo, hi), order):
                recs.append(dict(id=self.ids[src], chrom=self.chrom[src], start=self.start[slot], end=self.end[slot],
                                 strand="+" if self.strand[src] == 1 else "-", og=self.og[src]))
            i = hi
        return Genome(recs)


def partner_arrays(A, B, pairs):
    """pairs = [(id in A, id in B)] one-to-one. Returns (partner index in B for every gene of A, or -1; same for B)."""
    pa, pb = [-1] * len(A), [-1] * len(B)
    for a, b in pairs:
        i, j = A.index[a], B.index[b]
        if pa[i] != -1 or pb[j] != -1:
            raise ValueError("pairs are not one-to-one: %s / %s" % (a, b))
        pa[i], pb[j] = j, i
    return pa, pb


def lis_length(seq):
    """length of the longest strictly increasing subsequence"""
    tails = []
    for x in seq:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(x)
        else:
            tails[lo] = x
    return len(tails)


def cum_partnered(part):
    """c[i] = number of genes with a partner at an index below i (length len + 1)"""
    c = [0] * (len(part) + 1)
    for i, x in enumerate(part):
        c[i + 1] = c[i] + (1 if x >= 0 else 0)
    return c


def _adjacent_tandem(G, i, lo, hi):
    """1 if the gene just before or just after gene i (same chromosome) belongs to an orthogroup that occurs
    more than once in the window lo..hi"""
    seen = {}
    for k in range(lo, hi):
        if G.og[k]:
            seen[G.og[k]] = seen.get(G.og[k], 0) + 1
    for k in (i - 1, i + 1):
        if lo <= k < hi and G.og[k] and seen[G.og[k]] > 1:
            return 1
    return 0


POSITION_CLASSES = ("position-supported", "neighbourhood-supported, position-discordant", "neighbourhood-supported, position unresolved",
                    "neighbourhood-discordant", "unresolved")


def classify_position4(neighbourhood_class, inside_interval, adjacent_tandem):
    """Final class of a pair in one window (author decision 2026-11-29). The neighbourhood class is kept as it is;
    this adds the position reading:
      position-supported                            neighbourhood supported and the partner lies inside the interval bounded
                                                    by the partners of the nearest flanking anchors, in the block direction
      neighbourhood-supported, position-discordant  neighbourhood supported, partner outside that interval (or it is itself
                                                    the partner of a flanking anchor)
      neighbourhood-supported, position unresolved  neighbourhood supported but no interval can be read (block direction
                                                    mixed), or outside the interval while a tandem-array gene lies directly
                                                    beside a focal gene (array copies make the interval unreliable)
      neighbourhood-discordant / unresolved         as the neighbourhood class"""
    if neighbourhood_class == "discordant":
        return POSITION_CLASSES[3]
    if neighbourhood_class != "supported":
        return POSITION_CLASSES[4]
    if inside_interval != inside_interval:
        return POSITION_CLASSES[2]
    if inside_interval == 1:
        return POSITION_CLASSES[0]
    return POSITION_CLASSES[2] if adjacent_tandem else POSITION_CLASSES[1]


def classify_position(neighbourhood_class, block_direction, pos_offset, adjacent_tandem, tolerance=0, other_at_predicted=0):
    """Position class, separate from the neighbourhood class and never replacing it.
      discordant   the neighbourhood class is discordant, or the partner is not at the rank the chain predicts
      unresolved   the neighbourhood class is unresolved; or the block direction is mixed / undetermined; or the
                   partner is off the predicted rank while a tandem-array gene lies directly beside a focal gene
                   (array copies make ranks unreliable there: unresolved, never discordant)
      supported    the partner is at the predicted rank (|pos_offset| <= tolerance; tolerance 0 = PROPOSAL) and,
                   at offset 0, it is itself the partnered gene holding that rank"""
    if neighbourhood_class == "discordant":
        return "discordant"
    if neighbourhood_class != "supported" or block_direction not in ("forward", "reversed") or pos_offset != pos_offset:
        return "unresolved"
    if abs(pos_offset) <= tolerance and not (pos_offset == 0 and other_at_predicted):
        return "supported"
    return "unresolved" if adjacent_tandem else "discordant"


def _tandem(G, lo, hi):
    """genes of the window (focal included) whose orthogroup occurs more than once in the window"""
    seen = {}
    for i in range(lo, hi):
        if G.og[i]:
            seen[G.og[i]] = seen.get(G.og[i], 0) + 1
    return sum(n for n in seen.values() if n > 1)


def measure(A, B, ai, bi, W, pa, pb, settings=None, ca=None, cb=None):
    """All measures of the pair (gene ai of genome A, gene bi of genome B) for one window W. REFERENCE
    implementation (one pair at a time); fast.measure_many gives the same values for many pairs at once.
    pa / pb = partner arrays. In a control the pair (ai, bi) need not be a true pair: a neighbour whose partner
    is bi itself, or bi's own partner among A's neighbours, is left out and counted in n_collide.

    Position-aware measure (separate from the shared-neighbour class). Ranks are counted among genes that have a
    one-to-one partner only ("partnered rank"), so genes without a partner do not shift anything. In a collinear
    block every shared neighbour predicts where the partner should be: its own partnered rank in B minus (forward)
    or plus (reversed) its partnered-rank distance to the focal gene in A. pos_offset = partnered rank of the
    partner minus the median prediction: 0 = at the predicted rank, +-1 = one partnered gene away, and so on; nan
    when fewer than 2 shared neighbours or the block direction is mixed. The partnered rank of a gene = number of
    partnered genes before it on the genome (catalogue as it is, also in a control). pos_other_at_predicted = 1
    when ANOTHER partnered gene holds the predicted rank: the offset is not 0, or the offset is 0 but the gene
    tested is not the partner of the focal gene (a control replacement without a partner of its own, sitting just
    before the true partner)."""
    s = settings or SETTINGS
    ca = ca if ca is not None else cum_partnered(pa)
    cb = cb if cb is not None else cum_partnered(pb)

    def cbp(q):                                   # partnered genes of B below index q
        return cb[q]
    alo, ahi = A.window(ai, W)
    blo, bhi = B.window(bi, W)
    xs, ys, rel, pred = [], [], [], []
    anchors, partnered = [], []                   # (x, y) of flanking anchors (y = 0: its partner is bi itself); (x, partner) of partnered neighbours
    n_pa = n_collide = 0
    left = right = 0
    for n in range(alo, ahi):
        if n == ai:
            continue
        p = pa[n]
        if p < 0:
            continue
        partnered.append((n - ai, p))
        if p == bi:
            n_collide += 1
            anchors.append((n - ai, 0))
            continue
        n_pa += 1
        if blo <= p < bhi:
            anchors.append((n - ai, p - bi))
            xs.append(n - ai)
            ys.append(p - bi)
            rel.append(A.strand[n] * B.strand[p])
            pred.append((ca[n] - ca[ai], cbp(p) - cbp(bi)))
            if n < ai:
                left += 1
            else:
                right += 1
    n_pb = 0
    for q in range(blo, bhi):
        if q != bi and pb[q] >= 0 and pb[q] != ai:
            n_pb += 1
    shared = len(xs)
    nan = float("nan")
    denom = max(n_pa, n_pb)
    out = dict(W=W, n_left_a=ai - alo, n_right_a=ahi - 1 - ai, n_left_b=bi - blo, n_right_b=bhi - 1 - bi,
               n_partner_a=n_pa, n_partner_b=n_pb, shared=shared, shared_left=left, shared_right=right,
               shared_frac_a=shared / n_pa if n_pa else nan, shared_frac_b=shared / n_pb if n_pb else nan,
               shared_frac=shared / denom if denom else nan, n_collide=n_collide,
               chr_end=int(ai - alo < W or ahi - 1 - ai < W or bi - blo < W or bhi - 1 - bi < W),
               tandem_a=_tandem(A, alo, ahi), tandem_b=_tandem(B, blo, bhi),
               span_a=(A.start[alo], A.end[ahi - 1]), span_b=(B.start[blo], B.end[bhi - 1]),
               focal_rel=A.strand[ai] * B.strand[bi])
    if shared >= 2:
        fwd, rev = lis_length(ys), lis_length([-y for y in ys])
        best = max(fwd, rev)
        of = best / shared
        if fwd != rev and of >= s["order_min"]:
            direction = "forward" if fwd > rev else "reversed"
        else:
            direction = "mixed"
        side_f = sum(1 for x, y in zip(xs, ys) if (x < 0) == (y < 0)) / shared
        side = side_f if direction == "forward" else (1 - side_f if direction == "reversed" else max(side_f, 1 - side_f))
        exp = 1 if direction == "forward" else (-1 if direction == "reversed" else 0)
        out.update(order_chain_forward=fwd, order_chain_reversed=rev, order_chain=best, order_frac=of, block_direction=direction,
                   side_frac=side, orient_agree_direction=sum(1 for r in rel if r == exp) / shared if exp else nan)
    else:
        out.update(order_chain_forward=shared, order_chain_reversed=shared, order_chain=shared, order_frac=nan,
                   block_direction="undetermined", side_frac=nan, orient_agree_direction=nan)
    out["adjacent_tandem"] = int(_adjacent_tandem(A, ai, alo, ahi) or _adjacent_tandem(B, bi, blo, bhi))
    if out["block_direction"] in ("forward", "reversed"):
        d = 1 if out["block_direction"] == "forward" else -1
        v = sorted(yb - d * xa for xa, yb in pred)
        med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2.0
        out["pos_offset"] = float(-med) + 0.0
        target = cbp(bi) + med                     # partnered rank the chain predicts
        out["pos_other_at_predicted"] = int((med != 0 and med == int(med) and cbp(B.lo[bi]) <= target < cbp(B.hi[bi]))
                                            or (med == 0 and pb[bi] != ai))
    else:
        out["pos_offset"] = nan
        out["pos_other_at_predicted"] = 0
    # interval between the nearest flanking anchors, and immediate-neighbour agreement (author decision 2026-11-29)
    out.update(pos_inside_interval=nan, pos_one_sided=0, imm_agree=0, imm_n=0)
    if out["block_direction"] in ("forward", "reversed"):
        d = 1 if out["block_direction"] == "forward" else -1
        la = [a for a in anchors if a[0] < 0]
        ra = [a for a in anchors if a[0] > 0]
        okl = (d * la[-1][1] < 0) if la else True
        okr = (d * ra[0][1] > 0) if ra else True
        if la or ra:
            out["pos_inside_interval"] = float(okl and okr)
            out["pos_one_sided"] = int(not (la and ra))
        lp = [a for a in partnered if a[0] < 0]
        rp = [a for a in partnered if a[0] > 0]
        for side, lst in ((-1, lp[-1:]), (1, rp[:1])):
            for _, pp in lst:
                out["imm_n"] += 1
                out["imm_agree"] += int(B.chrom[pp] == B.chrom[bi] and cb[pp] - cb[bi] == side * d)
    out["orient_agree_focal"] = sum(1 for r in rel if r == out["focal_rel"]) / shared if shared else nan
    out["nb_rel_same"] = sum(1 for r in rel if r == 1)
    out["nb_rel_opposite"] = sum(1 for r in rel if r == -1)
    return out


def classify(shared, shared_frac, n_partner_a, n_partner_b, threshold, settings=None):
    """unresolved / supported / discordant for one pair and window"""
    s = settings or SETTINGS
    if min(n_partner_a, n_partner_b) < s["min_partner"]:
        return "unresolved"
    if shared >= s["min_shared"] and shared_frac >= threshold - 1e-12:
        return "supported"
    return "discordant"


def overlaps(span, intervals):
    """True if the closed 1-based span (start, end) touches a 0-based half-open interval of the sorted list"""
    s, e = span
    for a, b in intervals:
        if a < e and b > s - 1:
            return True
    return False


# ------------------------------------------------------------------------------------------------ controls
def control_partners(B, bi, kind, rng, k=0):
    """index of the replacement partner in genome B for a control, or -1 when it does not exist
       shift          the gene k ranks away on the same chromosome (sign drawn; the other sign if out of range)
       same_chrom     a random other gene of the same chromosome
       other_chrom    a random gene of another chromosome"""
    lo, hi = B.lo[bi], B.hi[bi]
    if kind == "shift":
        sign = 1 if rng.below(2) else -1
        for sg in (sign, -sign):
            j = bi + sg * k
            if lo <= j < hi:
                return j
        return -1
    if kind == "same_chrom":
        if hi - lo < 2:
            return -1
        j = lo + rng.below(hi - lo - 1)
        return j + 1 if j >= bi else j
    if kind == "other_chrom":
        n = len(B) - (hi - lo)
        if n <= 0:
            return -1
        j = rng.below(n)
        return j if j < lo else j + (hi - lo)
    raise ValueError(kind)


def calibrate(values_by_group, neg_groups, settings=None):
    """Threshold on shared_frac from the controls.
    values_by_group = {group: [(shared, shared_frac, n_partner_a, n_partner_b)]}; neg_groups = the groups pooled as
    NEG-. Returns (threshold, scan) where scan = [dict(threshold, group, n, n_assessable, supported, share_all,
    share_assessable)] for every grid value and group, and threshold = the smallest grid value whose pooled NEG-
    false-support share (of assessable NEG- pairs) is at or below target_false_support; nan if none."""
    s = settings or SETTINGS
    scan, chosen = [], float("nan")
    for t in s["threshold_grid"]:
        pooled_sup = pooled_n = 0
        for g, vals in values_by_group.items():
            cls = [classify(sh, fr, na, nb, t, s) for sh, fr, na, nb in vals]
            n = len(cls)
            nass = sum(c != "unresolved" for c in cls)
            sup = sum(c == "supported" for c in cls)
            scan.append(dict(threshold=t, group=g, n=n, n_assessable=nass, supported=sup,
                             share_all=sup / n if n else float("nan"), share_assessable=sup / nass if nass else float("nan")))
            if g in neg_groups:
                pooled_sup += sup
                pooled_n += nass
        fsr = pooled_sup / pooled_n if pooled_n else float("nan")
        scan.append(dict(threshold=t, group="NEG-pooled", n=pooled_n, n_assessable=pooled_n, supported=pooled_sup,
                         share_all=fsr, share_assessable=fsr))
        if chosen != chosen and fsr == fsr and fsr <= s["target_false_support"]:
            chosen = t
    return chosen, scan
