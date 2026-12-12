"""Fixture determinism, the command line (no argument = self-test), output schemas, argument resolution."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from aamultik import fixture, pipeline, selftest, settings         # noqa: E402
from aamultik.rng import SplitMix64                                # noqa: E402

CLI = os.path.join(CODE, "multik.py")


def run_cli(*args, cwd=None):
    return subprocess.run([sys.executable, CLI] + list(args), capture_output=True, text=True, cwd=cwd or CODE)


def slurp(path, mode="r"):
    with open(path, mode, **({} if "b" in mode else {"encoding": "utf-8"})) as fh:
        return fh.read()


def spit(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def table_hashes(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.endswith(".tsv"):
                out[os.path.relpath(os.path.join(root, f), folder)] = hashlib.sha256(slurp(os.path.join(root, f), "rb")).hexdigest()
    return out


class Determinism(unittest.TestCase):
    def test_generator_is_portable_and_seeded(self):
        r = SplitMix64(1234567)
        self.assertEqual([r.next() for _ in range(3)], [6457827717110365317, 3203168211198807973, 9817491932198370423])   # SplitMix64 reference values
        self.assertEqual(SplitMix64(1, "a").next(), SplitMix64(1, "a").next())
        self.assertNotEqual(SplitMix64(1, "a").next(), SplitMix64(1, "b").next())

    def test_fixture_files_equal_the_generator(self):
        for name, text in fixture.render().items():
            with open(os.path.join(fixture.FIXTURE_DIR, name), encoding="utf-8", newline="") as fh:
                self.assertEqual(fh.read(), text, name)

    def test_fixture_content(self):
        b = fixture.build()
        self.assertEqual(len(b["families"]), 24)
        labels = {r["label"] for r in b["reference_pairs"]}
        self.assertTrue(all(x.startswith(("POS-", "NEG-")) for x in labels))
        self.assertTrue({"POS-orthologue", "POS-domain", "POS-truncated", "NEG-wrong-paralogue", "NEG-shared-domain-architecture",
                         "NEG-shuffled", "NEG-unrelated-lenmatched"} <= labels)
        kinds = [d["kind"] for d in b["families"].values()]
        self.assertEqual((kinds.count("identical_B_copies"), kinds.count("recent_duplicate")), (2, 2))
        self.assertTrue(all(x["case_id"].startswith(("POS-", "NEG-")) for x in b["sixframe"]["cases"]))

    def test_two_runs_give_identical_tables(self):
        a, b = tempfile.mkdtemp(prefix="aamultik_a_"), tempfile.mkdtemp(prefix="aamultik_b_")
        try:
            selftest.run_fixture(a)
            selftest.run_fixture(b)
            ha, hb = table_hashes(a), table_hashes(b)
            self.assertEqual(ha, hb)
            self.assertGreaterEqual(len(ha), 9)
        finally:
            shutil.rmtree(a, ignore_errors=True)
            shutil.rmtree(b, ignore_errors=True)


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.out = tempfile.mkdtemp(prefix="aamultik_cli_")

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_no_argument_runs_the_selftest(self):
        r = run_cli()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SELFTEST PASSED", r.stdout)
        self.assertIn("SYNTHETIC FIXTURE (not a production result)", r.stdout)
        self.assertNotIn("FAIL", r.stdout)

    def test_selftest_fails_when_expected_values_differ(self):
        """the comparison with the frozen expected values (no second fixture run: 5-minute test budget)"""
        d = json.loads(slurp(selftest.EXPECTED))
        self.assertEqual(selftest._same(d, json.loads(json.dumps(d))), [])
        e = json.loads(json.dumps(d))
        e["n_reference_pairs"] += 1
        diff = selftest._same(d, e)
        self.assertEqual(len(diff), 1)
        self.assertIn("n_reference_pairs", diff[0])
        e = json.loads(json.dumps(d))
        e["benchmark"].pop(sorted(e["benchmark"])[0])
        self.assertTrue(any("one side only" in x for x in selftest._same(d, e)))

    def test_profile_resolves_its_arguments_and_writes_the_schema(self):
        r = run_cli("profile", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("[FIXTURE]", r.stdout)
        t = pipeline.read_tsv(os.path.join(self.out, "pair_profiles.tsv"))
        self.assertEqual(list(t.columns), pipeline.PAIR_PROFILE_COLUMNS)
        self.assertEqual(sorted(set(t["k"].astype(int))), [2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(len(t), 7 * t["pair_id"].nunique())
        self.assertNotIn("0", set(t.loc[t["k_status"].str.startswith("NA"), "jaccard_set"]))      # NA is written NA, never 0
        man = json.loads(slurp(os.path.join(self.out, "run_manifest_profile.json")))
        self.assertEqual(man["input_kind"], "fixture")
        self.assertIn("does not establish orthology", man["statement"])
        self.assertEqual({o["file"] for o in man["outputs"]}, {"pair_profiles.tsv", "pair_summary.tsv"})
        self.assertTrue(all(len(i["sha256"]) == 64 for i in man["inputs"]))

    def test_user_inputs_from_paths_file_and_command_line(self):
        fa = os.path.join(self.out, "my.faa")
        spit(fa, ">a\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ\n>b\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVA*\n>c\nMK\n")
        pairs = os.path.join(self.out, "my_pairs.tsv")
        spit(pairs, "seq_a\tseq_b\na\tb\na\tc\n")
        spit(os.path.join(self.out, "multik_paths.json"), json.dumps({"fasta": [fa], "out": os.path.join(self.out, "res")}))
        r = run_cli("profile", "--pairs", pairs, cwd=self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("paths file", r.stdout)
        self.assertNotIn("FIXTURE", r.stdout)
        w = pipeline.read_tsv(os.path.join(self.out, "res", "pair_summary.tsv")).set_index("seq_b")
        self.assertEqual(w.loc["c", "jaccard_set_k4"], "NA")                      # 2-residue protein: not assessable
        self.assertEqual(w.loc["c", "legacy_j4_distinct_set"], "0")               # the legacy mode keeps its own 0
        self.assertGreater(float(w.loc["b", "jaccard_set_k4"]), 0.9)
        man = json.loads(slurp(os.path.join(self.out, "res", "run_manifest_profile.json")))
        self.assertEqual(man["input_kind"], "user")

    def test_user_and_fixture_inputs_are_never_mixed(self):
        fa = os.path.join(self.out, "my.faa")
        spit(fa, ">a\nMKTAYIAKQRQ\n")
        r = run_cli("profile", "--fasta", fa, "--out", self.out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("give them all", r.stderr + r.stdout)

    @unittest.skipIf(not (os.path.isfile(selftest.REAL_FASTA) and os.path.isfile(selftest.REAL_TSV)),
                     "real regression fixture (fixture/real_1to1_regression.faa + _pairs.tsv) is not in this copy: tools/sync_from_lanes.py "
                     "excludes it on purpose (real protein sequences); built in the lane by tools/build_real_regression_fixture.py; never faked")
    def test_legacy_j4_command_is_the_set_mode(self):
        r = run_cli("legacy-j4", "--fasta", selftest.REAL_FASTA, "--pairs", selftest.REAL_TSV, "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stderr)
        t = pipeline.read_tsv(os.path.join(self.out, "legacy_j4.tsv"))
        self.assertEqual([float(x) for x in t["legacy_j4_distinct_set"]], [float(x) for x in t["stored_jaccard4"]])
        self.assertTrue(t["mode"].str.contains("unweighted set Jaccard").all())

    def test_rank_and_sixframe_commands_on_the_fixture(self):
        r = run_cli("rank", "--out", self.out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("benchmark decision on these inputs:", r.stdout)
        t = pipeline.read_tsv(os.path.join(self.out, "candidate_rankings.tsv"))
        self.assertEqual(list(t.columns), pipeline.RANKING_COLUMNS)
        for f in ("benchmark_comparison.tsv", "changed_matches.tsv", "reference/reference_profiles.tsv", "reference/reference_pairs.tsv"):
            self.assertTrue(os.path.isfile(os.path.join(self.out, f)), f)
        r = run_cli("sixframe", "--out", os.path.join(self.out, "six"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        s = pipeline.read_tsv(os.path.join(self.out, "six", "sixframe_candidates.tsv"))
        self.assertEqual(int((s["row_type"] == "ALL_FRAMES").sum()), 6)

    def test_settings_block_and_overrides(self):
        r = run_cli("settings")
        self.assertIn("[precedent]", r.stdout)
        self.assertEqual(settings.parse_override("min_stratum_n=5"), ("min_stratum_n", 5))
        self.assertEqual(settings.parse_override("ks=3,4,5"), ("ks", (3, 4, 5)))
        with self.assertRaises(KeyError):
            settings.parse_override("not_a_setting=1")
        r = run_cli("profile", "--set", "ks=3,4,5", "--out", self.out)
        self.assertEqual(sorted(set(pipeline.read_tsv(os.path.join(self.out, "pair_profiles.tsv"))["k"])), ["3", "4", "5"])
        self.assertNotEqual(run_cli("selftest", "--set", "ks=3,4").returncode, 0)


if __name__ == "__main__":
    unittest.main()
