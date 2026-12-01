"""otosynteny: local microsynteny support of one-to-one orthologue pairs (addendum of spec 08 v1.1, 2026-11-29).

Separate from the multi-k matcher (aamultik) and from the multicopy HOG work. No gene trees, no alignment.
What it measures, per pair and per window of +-W protein-coding genes (W = 3, 5, 10), the focal pair excluded:
shared neighbours (content), collinear order (forward or reversed), relative orientation, block direction.
The three are reported separately. A reversed block is conserved order in reverse, not a loss.

Local microsynteny SUPPORTS an orthologue assignment; it does not prove it, and missing support does not show
that a pair is wrong (rearrangements move true orthologues). The 4-mer Jaccard describes sequence divergence and
is not a validation of orthology.
"""
from .core import Genome, measure, classify, SETTINGS, lis_length          # noqa: F401
