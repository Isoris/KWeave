"""Phase B0 definitions that are written next to every use (author 7 Dec 2026)."""
from __future__ import annotations

NLR_DISAGREEMENT_OF_RECORD = dict(
    statistic_id="NLR_A18_copy_vs_junction_word_disagreement",
    numerator_definition="copy x fish cells in which the class of the copy-word block (B1, primary channel copy_k31) differs from the class of the junction-word block "
                         "(B4, primary channel junction_k31 of the record); 'not observed' and 'depleted' count as one class",
    denominator_definition="copy x fish cells of the NLR A18 benchmark (40 records x 30 fish = 1,200) in which BOTH blocks are decided "
                           "(>= 3 regions in the library of the block and a decided class)",
    context_only="shared-tier words on the record (B2 OG-shared, B3 family-shared) and mapped CDS depth (B5) are context: listed, never counted",
    statistical_unit="copy x fish cell",
    conditioning="class cuts 0.25 / 0.75 of the reference-word dosage (dosage is not copy number); minimum 3 regions; WL57 calibration questions open: PROVISIONAL",
    wording="word-level disagreement between two word sets of the same record; absence of reference words is not a deletion")
HISTORICAL_LABEL = "HISTORICAL DENOMINATOR (superseded; never the current statistic)"
CURRENT_LABEL = "CURRENT STATISTIC (figure of record, author 7 Dec 2026)"


def nlr_disagreement_text(num, den):
    d = NLR_DISAGREEMENT_OF_RECORD
    return (f"{num} of {den} ({100.0 * num / den:.1f} %): {d['numerator_definition']}; denominator: {d['denominator_definition']}; {d['context_only']}")


def independence_note(block_primary, in_combined_status, shared_only, primary_channel):
    """Corrected note of MULTI_MARKER_CHANNEL_TABLE (recheck R3): 'block primary' only where block_primary is True."""
    if shared_only:
        return "NOT automatically independent: its words are contained in the inclusive library; shares reads, molecular regions and normalisation with it"
    if block_primary:
        return ("block primary; blocks share the reads of one library" if in_combined_status
                else "block primary of a context block (listed, not counted); blocks share the reads of one library")
    return (f"NOT a block primary: same reference positions as the block primary {primary_channel} (other read policy or other k); "
            "one piece of evidence together with it, never counted separately")
