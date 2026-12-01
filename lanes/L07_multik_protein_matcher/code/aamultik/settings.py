"""The one settings block of aamultik (task F-C02, 2026-11-29).

Every numeric value below is either a PRECEDENT (taken unchanged from a named existing script) or a PROPOSAL
(needed by the code, not approved by the author, not calibrated on project data). Nothing here is a validated
threshold. Change values by passing a modified copy of SETTINGS (see `with_overrides`) or with `--set key=value`
on the command line; the values used are written into every run manifest.
"""
import copy

TOOL_VERSION = "aamultik 0.1.0 (F-C02, 2026-11-29)"
SCHEMA_VERSION = "aamultik-schema-1"

SETTINGS = {
    # ---- profile definition -------------------------------------------------------------------------------
    "ks": (2, 3, 4, 5, 6, 7, 8),              # spec 08 v1.1: k = 2..8
    "alphabet": "ACDEFGHIKLMNPQRSTVWY",        # 20 standard residues; any other character makes a window invalid
    # ---- NA and window flags ------------------------------------------------------------------------------
    "na_below_valid_windows": 1,               # PROPOSAL: a k with fewer valid windows than this on either side is NA
    "flag_below_valid_windows": 30,            # PRECEDENT c06_within_domain.py: "< 30 valid 4-mers on either side are flagged"
    # ---- sequence flags -----------------------------------------------------------------------------------
    "lowcomp_window": 12,                      # PRECEDENT W40b common.py lowcomp_fraction(w=12, thr=2.2)
    "lowcomp_entropy_bits": 2.2,               # PRECEDENT W40b common.py
    "lowcomp_flag_fraction": 0.20,             # PROPOSAL: low-complexity share of a sequence at or above which it is flagged
    "length_ratio_flag": 0.80,                 # PROPOSAL: min/max length below this = LENGTH_RATIO_LOW
    "short_length_flag": 50,                   # PROPOSAL: shorter sequence below this many residues = SHORT_SEQUENCE
    # ---- strata of the empirical reference ----------------------------------------------------------------
    "length_bins": (100, 300),                 # PROPOSAL: shorter-sequence length bins  <100 / 100-299 / >=300
    "min_stratum_n": 20,                       # PROPOSAL: minimum reference pairs per class in a stratum, else back off
    # ---- family splits ------------------------------------------------------------------------------------
    "split_names": ("calibration", "tuning", "test"),
    "split_fractions": (0.50, 0.25, 0.25),     # PROPOSAL
    "seed": 20261129,                          # deterministic seed for splits, bootstrap and the fixture
    # ---- joint (covariance-aware) score -------------------------------------------------------------------
    "cov_shrinkage": 0.10,                     # PROPOSAL: shrinkage of the covariance toward its diagonal
    "cov_variance_floor": 1e-3,                # PROPOSAL: ridge added to the diagonal (sd floor about 0.03)
    "rank_contrast": "HARD",                   # PROPOSAL: class the ranking score contrasts POS with (falls back to NEG)
    # ---- candidate ranking --------------------------------------------------------------------------------
    "ambiguity_margin_jaccard": 0.02,          # PROPOSAL: top-1 minus top-2 below this = AMBIGUOUS_MARGIN (Jaccard scores)
    "ambiguity_margin_llr": 2.0,               # PROPOSAL: same for the joint log-likelihood-ratio scores
    # ---- benchmark ----------------------------------------------------------------------------------------
    "bootstrap_n": 500,                        # PROPOSAL: family-level bootstrap replicates
    "bootstrap_ci": (2.5, 97.5),
    # ---- six-frame candidates -----------------------------------------------------------------------------
    "sixframe_min_aa": 30,                     # PROPOSAL: shortest stop-to-stop segment reported as a candidate
    "sixframe_report_top": 5,                  # PROPOSAL: segments listed per query and window (plus the ALL_FRAMES row)
}

PRECEDENT_KEYS = ("flag_below_valid_windows", "lowcomp_window", "lowcomp_entropy_bits")


def with_overrides(overrides=None, base=None):
    """Return a copy of the settings with the given keys replaced (unknown keys are an error)."""
    s = copy.deepcopy(base if base is not None else SETTINGS)
    for k, v in (overrides or {}).items():
        if k not in s:
            raise KeyError("unknown setting: %s" % k)
        s[k] = v
    return s


def parse_override(text, base=None):
    """'key=value' from the command line -> (key, value typed like the default)."""
    base = base if base is not None else SETTINGS
    key, _, val = text.partition("=")
    if key not in base:
        raise KeyError("unknown setting: %s" % key)
    d = base[key]
    if isinstance(d, tuple):
        typ = type(d[0])
        return key, tuple(typ(x) for x in val.split(","))
    return key, type(d)(val)
