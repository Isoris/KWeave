# Hard-coded absolute paths in the copied code (KWeave)

Scan of the code under `lanes/` on the sync date (patterns `F:\`, `D:\`, `C:\`, `E:\` with `\`, `\\` or `/`, and `/mnt/<x>/`).
These lines make the repository non-portable: they point to the author's disks. They were NOT edited (the lanes are the
working copies); a portable version needs each one turned into a setting, an argument or a path relative to the file.

Total: **109 lines in 23 files**.

## Per file

| file | lines |
|---|---|
| `lanes/L07_multik_protein_matcher/code/aamultik/__init__.py` | 1 |
| `lanes/L07_multik_protein_matcher/code/aamultik/legacy.py` | 5 |
| `lanes/L07_multik_protein_matcher/code/otosynteny/real.py` | 4 |
| `lanes/L07_multik_protein_matcher/code/tests/test_sixframe.py` | 1 |
| `lanes/L07_multik_protein_matcher/code/tools/build_real_regression_fixture.py` | 2 |
| `lanes/L09_nucleotide_kmer_engine/code/nkmer/settings.py` | 1 |
| `lanes/L09_nucleotide_kmer_engine/code/nkmer_paths.json` | 4 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py` | 7 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_mir430_30fish.py` | 3 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_profile_pass.py` | 1 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py` | 7 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py` | 7 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py` | 12 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py` | 18 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_report.py` | 2 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_stream_count.py` | 3 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07d_cohort_by_cc_inversion.py` | 5 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/fc07e_mapq_bins.py` | 2 |
| `lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json` | 12 |
| `lanes/L09_nucleotide_kmer_engine/code/tests/data/fc07c_stream_count_before_MAPQ_bins_20261201.py` | 2 |
| `lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07b_stream.py` | 1 |
| `lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py` | 7 |
| `lanes/L09_nucleotide_kmer_engine/code/tests/test_nkmer.py` | 2 |

## Every line (file:line, text cut at 150 characters)

```text
lanes/L09_nucleotide_kmer_engine/code/nkmer_paths.json:2: "_comment": "Paths the CLI uses when an argument is not given. Edit here; nothing is hard-coded in the code. Reference = corrected assembly fClaHyb v1
lanes/L09_nucleotide_kmer_engine/code/nkmer_paths.json:3: "reference": "D:\\fClaHyb_v1.0.1_2026-11-29\\fClaHyb_v1.0.1_GarMac_LG.fa",
lanes/L09_nucleotide_kmer_engine/code/nkmer_paths.json:7: "exclude_bed": ["F:\\data\\manuscript_ready\\_assembly\\known_assembly_duplicates_2026-10-31.bed"],
lanes/L09_nucleotide_kmer_engine/code/nkmer_paths.json:9: "cache_dir": "D:\\_WL_GFC_SD_closure_2026-11-29_data\\L09_nucleotide_kmer_engine\\cache"
lanes/L09_nucleotide_kmer_engine/code/nkmer/settings.py:104: "default_cache_dir": (r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache", "proposal",
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:27: REF = r"D:\fClaHyb_v1.0.2_2026-11-29\fClaHyb_v1.0.2_GarMac_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:28: MASK = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:29: GFF = {h: rf"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed\fClaHyb_{h}_LG.busco_miniprot.gff" for h in
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:30: V10 = {"Gar": r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"}
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:31: CACHE = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:32: OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\control_sets"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_busco_controlset.py:33: PANEL = r"D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\final_panel.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_mir430_30fish.py:22: sys.path.insert(0, r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code")
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_mir430_30fish.py:31: DUMPS = r"D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\counts"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_mir430_30fish.py:32: SHEET = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\SEED_WGS_SUMMARY.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_profile_pass.py:24: TMP = os.environ.get("TMP", r"D:\_tmp_kmer_engine_F-C07b")
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:25: OLD_REF = r"D:\fClaHyb_v1.0.1_2026-11-29\fClaHyb_v1.0.1_GarMac_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:26: NEW_REF = r"D:\fClaHyb_v1.0.2_2026-11-29\fClaHyb_v1.0.2_GarMac_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:27: NEW_SHA = "38af451986484af928a2e85324e20c4b593330fcb138d913f3023cea8c9d8dd4"          # D:\fClaHyb_v1.0.2_2026-11-29\SHA256SUMS.txt
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:28: MASK = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:29: PILOT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\pilot_5S_miR430_2026-11-29"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:31: CACHE = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_rebuild_v102.py:32: OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\rebuild_v1.0.2"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:26: sys.path.insert(0, r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code")
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:35: BIG = r"D:\_WL_kmer_three_fish_pilot_2026-11-29"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:37: OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\region_parity"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:39: REF = r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:40: CRAM_DIR = r"D:\fClaHyb_fish_full_cram_2026-11-15"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:41: GFF = {h: rf"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed\fClaHyb_{h}_LG.busco_miniprot.gff" for h in
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_region_parity.py:42: MASK = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:25: L16 = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:37: BIG = r"D:\_WL_kmer_three_fish_pilot_2026-11-29"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:39: OUT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:44: REF_GAR_V10 = r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:45: CRAM_DIR = r"D:\fClaHyb_fish_full_cram_2026-11-15"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:46: HIST_KMER = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_kmer_30fish.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:47: HIST_DEPTH = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_30fish.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:48: ARRAY_KMERS = r"D:\worklines_2026-11-26\W25_miR430_seed_test\kmer\array_kmers.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:49: READS = r"D:\worklines_2026-11-26\W25_miR430_seed_test\reads"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:50: GFF = {h: rf"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed\fClaHyb_{h}_LG.busco_miniprot.gff" for h in
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:51: MASK_V102 = r"D:\fClaHyb_v1.0.2_2026-11-29\MASK_INTERVALS_v1.0.2.bed"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07b_three_fish.py:52: FILE_REGISTRY = r"F:\data\_FILE_REGISTRY\FILES.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:39: L16 = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L16_kmer_three_fish_pilot\code"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:50: LANE = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:52: OUTD = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cohort_run_v102_2026-12-01"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:55: CACHE = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cache"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:56: REF102 = r"D:\fClaHyb_v1.0.2_2026-11-29\fClaHyb_v1.0.2_GarMac_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:59: REF_GAR_V10 = r"F:\data\fClaHyb_func_annotation_v1.0\fClaHyb_Gar\fClaHyb_Gar_genome\fClaHyb_Gar_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:60: REF_WSL = "/mnt/f/data/fClaHyb_func_annotation_v1.0/fClaHyb_Gar/fClaHyb_Gar_genome/fClaHyb_Gar_LG.fa"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:61: CRAM_DIR = r"D:\fClaHyb_fish_full_cram_2026-11-15"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:62: LIFTON = r"F:\data\manuscript_ready\_repetitive\analysis_k2p_method_check\work\lifton_members_final.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:63: NEG_NPY = r"D:\_WL_kmer_three_fish_pilot_2026-11-29\NEG_random_31mers_absent_v1.0_Gar.npy"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:64: BUSCO_SUBSET = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\F-C07b_2026-11-30\W25_controls_inside_BUSCO_miniprot_genes.npz"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:65: PILOT_RUNS = r"D:\_WL_kmer_three_fish_pilot_2026-11-29\runs"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:66: HIST_KMER = r"F:\data\manuscript_ready\_worklines_2026-11-26\W25_miR430_blocks\RESULTS\MIR430_COPY_NUMBER_kmer_30fish.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:67: FILE_REGISTRY = r"F:\data\_FILE_REGISTRY\FILES.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:68: GLUE = "/mnt/f/data/_WL_GFC_SD_closure_2026-11-29/L09_nucleotide_kmer_engine/code/pilot/fc07c_stream_count.py"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:454: f"python3 -B -W ignore '{GLUE}' --stdin --fish {fish} --words '/mnt/d/{union[3:].replace(chr(92), '/')}' --out '{wout}' "
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:495: wout = wsl_d(out)             # '/mnt/d/...' for the cohort folder, as before; correct for a root on another drive too
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_gfc.py:709: "  `cd F:\\data\\_WL_GFC_SD_closure_2026-11-29\\L09_nucleotide_kmer_engine\\code; python -B pilot\\fc07c_cohort_gfc.py run --go`",
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_report.py:13: W35 = r"F:\data\manuscript_ready\_worklines_2026-11-26\W35_population_markers_encodings\RESULTS\W35_dosage_per_fish_2026-11-27.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_cohort_report.py:140: "  F:\\data\\manuscript_ready\\_figure_upgrades_2026-11-26\\U1b_SD_panelE_WGS\\RESULTS\\WGS_aerolysin_Gar_array_30fish_2026-11-27.tsv (depth; other un
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_stream_count.py:14: python3 fc07c_stream_count.py --stdin --fish CGA315 --words /mnt/d/.../UNION_words.npy --out /mnt/d/.../fish/CGA315
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_stream_count.py:40: python3 fc07c_stream_count.py --stdin --fish CGA315 --words ... --out /mnt/d/.../mapq_bins/fish/CGA315 --mapq-edges 1,10,20,30,60
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07c_stream_count.py:70: ENGINE = here(r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine\code")
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07d_cohort_by_cc_inversion.py:15: LANE = r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07d_cohort_by_cc_inversion.py:17: LONG = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\cohort_run_v102_2026-12-01\COHORT_LONG_TABLE_v102_2026-12-01.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07d_cohort_by_cc_inversion.py:19: PNGD = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L09_nucleotide_kmer_engine\by_CC_inversion_2026-12-01"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07d_cohort_by_cc_inversion.py:20: GF = r"F:\data\Gariepinus_families_v1.0"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07d_cohort_by_cc_inversion.py:27: XWALK = r"F:\data\_WL_W26b_shared_parent_LP01_2026-12-01\RESULTS\CC_crosswalk_W26b_2026-12-01.tsv"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07e_mapq_bins.py:47: DEFAULT_ROOT = r"D:\_WL_GFC_SD_closure_2026-11-29_data\L34_MAPQ_2026-12-01\mapq_bins"
lanes/L09_nucleotide_kmer_engine/code/pilot/fc07e_mapq_bins.py:48: GFF_GAR = (r"F:\data\Siluriformes_comparative_v1.0\_synteny_geneanchor_miniprot\REDO_2026_final_frames\bed"
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:3: "reference": "D:\\fClaHyb_v1.0.1_2026-11-29\\fClaHyb_v1.0.1_GarMac_LG.fa",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:6: "out_dir": "D:\\_WL_GFC_SD_closure_2026-11-29_data\\L09_nucleotide_kmer_engine\\pilot_5S_miR430_2026-11-29",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:7: "cache_dir": "D:\\_WL_GFC_SD_closure_2026-11-29_data\\L09_nucleotide_kmer_engine\\cache",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:9: "mir430_annot_Gar": "F:\\data\\manuscript_ready\\_repetitive\\analysis_miR430_dotplot\\out\\annot_miR430_Gar.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:10: "mir430_annot_Mac": "F:\\data\\manuscript_ready\\_repetitive\\analysis_miR430_dotplot\\out\\annot_miR430_Mac.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:11: "mir430_unit_table": "F:\\data\\manuscript_ready\\_worklines_2026-11-26\\W25_miR430_blocks\\RESULTS\\UNIT_TABLE_2026-11-26.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:14: "mir430_pilot_array_kmers": "D:\\worklines_2026-11-26\\W25_miR430_seed_test\\kmer\\array_kmers.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:15: "mir430_pilot_final_panel": "D:\\worklines_2026-11-26\\W25_miR430_seed_test\\kmer\\final_panel.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:16: "mir430_pilot_30fish": "F:\\data\\manuscript_ready\\_worklines_2026-11-26\\W25_miR430_blocks\\RESULTS\\MIR430_COPY_NUMBER_kmer_30fish.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:17: "5S_copies_Gar": "D:\\5S_kmer_pilot_2026-11-28\\L01_context_separability\\RESULTS\\copies_kmer_Gar.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:18: "5S_copies_Mac": "D:\\5S_kmer_pilot_2026-11-28\\L01_context_separability\\RESULTS\\copies_kmer_Mac.tsv",
lanes/L09_nucleotide_kmer_engine/code/pilot/pilot_inputs.json:19: "cohort_cram_dir": "D:\\fClaHyb_fish_full_cram_2026-11-15",
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07b_stream.py:295: self.assertEqual(nkmer.cramsource.wsl_path(r"D:\a b\x.cram"), "/mnt/d/a b/x.cram")
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:54: union, wout, src = r"D:\x\panels\UNION_words.npy", "/mnt/d/x/fish/F1", "cram|F1|fp|samtools view -F 0x900 (WSL)|records=primary|all records"
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:59: f"python3 -B -W ignore '{C.GLUE}' --stdin --fish F1 --words '/mnt/d/{union[3:].replace(chr(92), '/')}' --out '{wout}' "
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:61: self.assertEqual(C.pipeline_text("F1", r"D:\c\F1.cram", union, wout, src, mr), old)
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:68: t = C.pipeline_text("F1", r"D:\c\F1.cram", r"D:\x\UNION_words.npy", "/mnt/d/y/fish/F1", src, 0, EDGES)
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:72: t = C.pipeline_text("F1", r"D:\c\F1.cram", r"D:\x\UNION_words.npy", "/mnt/d/y/fish/F1", src, 0, EDGES, "regions+unmapped", bed)
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:73: self.assertIn("-M -L '" + C.wsl_d(bed) + "' '/mnt/d/c/F1.cram' && ", t)
lanes/L09_nucleotide_kmer_engine/code/tests/test_fc07e_mapq_driver.py:74: self.assertIn("'/mnt/d/c/F1.cram' '*'; }", t)
lanes/L09_nucleotide_kmer_engine/code/tests/test_nkmer.py:110: "w35_common": r"F:\data\manuscript_ready\_worklines_2026-11-26\W35_population_markers_encodings\code\w35_common.py",
lanes/L09_nucleotide_kmer_engine/code/tests/test_nkmer.py:111: "kmer_lib": r"F:\data\manuscript_ready\_figure_upgrades_2026-11-26\U1d_SD_group_kmer_WGS\code\kmer_lib.py",
lanes/L09_nucleotide_kmer_engine/code/tests/data/fc07c_stream_count_before_MAPQ_bins_20261201.py:13: python3 fc07c_stream_count.py --stdin --fish CGA315 --words /mnt/d/.../UNION_words.npy --out /mnt/d/.../fish/CGA315
lanes/L09_nucleotide_kmer_engine/code/tests/data/fc07c_stream_count_before_MAPQ_bins_20261201.py:39: ENGINE = here(r"F:\data\_WL_GFC_SD_closure_2026-11-29\L09_nucleotide_kmer_engine\code")
lanes/L07_multik_protein_matcher/code/aamultik/__init__.py:5: import sys; sys.path.insert(0, r"F:\\data\\_WL_GFC_SD_closure_2026-11-29\\L07_multik_protein_matcher\\code")
lanes/L07_multik_protein_matcher/code/aamultik/legacy.py:10: Source: F:/data/Siluriformes_comparative_v1.0/_orthogroup_pairs_divergence_2026-10-29/
lanes/L07_multik_protein_matcher/code/aamultik/legacy.py:16: Source: F:/data/Siluriformes_comparative_v1.0/_domain_architecture_capsule_2026-10-30/
lanes/L07_multik_protein_matcher/code/aamultik/legacy.py:35: "s1": "F:/data/Siluriformes_comparative_v1.0/_orthogroup_pairs_divergence_2026-10-29/code/s1_pairs_identity_jaccard.py",
lanes/L07_multik_protein_matcher/code/aamultik/legacy.py:36: "w40b": "F:/data/manuscript_ready/_worklines_2026-11-26/W40b_kmer_jaccard_identity/code/common.py",
lanes/L07_multik_protein_matcher/code/aamultik/legacy.py:37: "c06": "F:/data/Siluriformes_comparative_v1.0/_domain_architecture_capsule_2026-10-30/code/common.py",
lanes/L07_multik_protein_matcher/code/otosynteny/real.py:21: B_ = "F:/data/Siluriformes_comparative_v1.0/"
lanes/L07_multik_protein_matcher/code/otosynteny/real.py:23: A_ = "F:/data/fClaHyb_func_annotation_v1.0/"
lanes/L07_multik_protein_matcher/code/otosynteny/real.py:35: "excluded_bed": "F:/data/manuscript_ready/_assembly/known_assembly_duplicates_2026-10-31.bed",
lanes/L07_multik_protein_matcher/code/otosynteny/real.py:39: "genespace_synhits": "D:/worklines_2026-11-27/W32/genespace_run/syntenicHits/fClaHybGar_vs_fClaHybMac.synHits.txt.gz",
lanes/L07_multik_protein_matcher/code/tests/test_sixframe.py:13: H08 = "F:/data/Siluriformes_comparative_v1.0/_hemizygous_arrays_2026-10-30/code/h08_genome_check.py"
lanes/L07_multik_protein_matcher/code/tools/build_real_regression_fixture.py:4: pairs table of record  F:/data/Siluriformes_comparative_v1.0/_orthogroup_pairs_divergence_2026-10-29/pairs_1to1_divergence_17sp.tsv
lanes/L07_multik_protein_matcher/code/tools/build_real_regression_fixture.py:19: B = "F:/data/Siluriformes_comparative_v1.0/"
```
