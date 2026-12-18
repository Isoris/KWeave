# How KWeave works: words and what they mark

*Gar* = haplotype of *Clarias gariepinus*, *Mac* = haplotype of *C. macrocephalus*, both from one F1 hybrid assembly (fClaHyb). Results are COMPUTED on unpublished data and may change with the next gene-family catalogue.

## Words that mark one ancestral gene

![Words that mark one ancestral gene](method_tree_words.png)

**Problem.** One short read does not show which of several similar genes it comes from, unless it carries a word of that gene.

**Figure.** Gene tree of 25 hatching-enzyme copies, with one 21-base word per ancestral gene. Each word is in every copy of its gene and in no other coding sequence of the two haplotypes. Below each word are the seven amino acids it spells, and what the other genes have at the same place in the protein alignment. Red marks a different amino acid.

**Whole genome.** The words of genes 3 and 4 occur once per labelled copy in the two genomes, both strands, and nowhere else. The words of genes 1 and 2 are in every labelled copy and at 8 further places (3 Gar, 5 Mac) without a labelled copy. A separate genome search by protein (`weavesuite recovery`, proposal of 18 December 2026, not yet checked independently) has a candidate copy over 7 of the 8 places (6 candidate intervals). The eighth place lies in an annotated gene model of 46 amino acids. Some of these copies carry a stop codon or a frame break, so a place is not a count of working genes.

**Limit.** The words were found by a script for this figure, not by `nkmer discover`. They have not been counted in reads yet.

Source: `make_kweave_tree_words.py` of the slide folder (18 Dec 2026), md5 `93623f4df1b977f175cdf7c4303e80ad`.

## Five kinds of words

![Five kinds of words](method_kinds_of_words.png)

A drawing, not data. The same read count means different things when the word is in one copy, in an orthogroup, in a family, across a junction, or inside a block.

A word that is not detected does not prove that the copy is lost. The fish may carry another version of it.

**Limit.** Groups come from HOGweave; junctions and blocks come from ArchWeave.

Source: `build_method_slides.py` of the slide folder (18 Dec 2026), md5 `adfb699c6ec3811ac4354ebbc479deb3`.
