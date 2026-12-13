"""Stage tables, source adapters and the working folder. Nothing is trained."""

import argparse
import ast
from pathlib import Path
import json
import re
import shlex
import tempfile
import unittest

from avito_repro.stages import adapters, fresh, table, workdir
from avito_repro.training.bundle import recipe

REPO = Path(__file__).resolve().parents[1]
CANDIDATE = REPO / "configs/mixes/u49_t43_h49w6.json"
FINAL = REPO / "configs/final/c_noG_u49.json"
C36 = REPO / "configs/final/c36_fk3_f5pure5w85_pp5sync_w1820.json"
C46A = REPO / "configs/final/c46a_ensk3_pure_add06.json"
C51B = REPO / "configs/final/c51b_warmC_p9_v33_a45_fut116.json"


class StageTable(unittest.TestCase):
    def test_every_mix_has_a_consistent_table(self):
        for mix in sorted((REPO / "configs/mixes").glob("*.json")):
            if mix.stem.startswith("u3k_"):
                continue  # line 150 has no passport yet
            stages = table.build(mix)
            self.assertEqual(table.check(stages), [], mix.name)
            self.assertEqual(stages[0]["id"], "pack")
            self.assertEqual(stages[-1]["id"], "mix:" + mix.stem)

    def test_candidate_table(self):
        stages = {s["id"]: s for s in table.build(CANDIDATE)}
        self.assertEqual(len(stages), 110)
        self.assertEqual(sum(s["device"] == "gpu" for s in stages.values()), 91)
        k3 = stages["train:seed149_d512L10_preM60L64_cmlm2_k3past"]
        self.assertEqual(k3["script"], "research_fable2/k3_overnight3p_v2.py")
        self.assertEqual(k3["env"], {"MLM_MIN_LEN": "64"})
        first, second = k3["phases"]
        self.assertEqual(first["until_event"], "pretrain_done")
        self.assertIn("--k3-train", first["argv"])
        self.assertEqual(first["argv"][first["argv"].index("--micro") + 1], "64")
        self.assertEqual(second["argv"][second["argv"].index("--micro") + 1], "128")
        tune = stages["finetune:fut2full_m49c3_s0"]
        self.assertEqual(tune["script"], "research_fable2/k3_ft_fut2_c0.py")
        self.assertIn("--full-p", tune["argv"])
        self.assertNotIn("--nofut", tune["argv"])
        line143 = stages["train:seed143_d640L10_preM60L64_cmlm"]
        self.assertEqual(line143["script"], "research_claude/cmlm_overnight3p.py")
        self.assertIn("train:pre1_mask", stages["train:seed117_pre1_nce3"]["after"])

    def test_adapters_find_their_markers_in_the_frozen_sources(self):
        for stage in table.build(CANDIDATE):
            if stage.get("adapter"):
                text = (workdir.SOURCES / stage["script"]).read_text()
                adapted = adapters.ADAPTERS[stage["adapter"]](text)
                compile(adapted, stage["script"], "exec")
                self.assertLess(len(adapted), len(text) + 400)


class FinalTable(unittest.TestCase):
    """Stages of the final c_noG_u49: anchor mix, fresh branch, final blend."""

    def test_final_table_is_consistent(self):
        stages = table.build(FINAL)
        ids = [s["id"] for s in stages]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(table.check(stages), [])
        self.assertEqual(ids[0], "pack")
        self.assertEqual(ids[-1], "final:c_noG_u49")
        self.assertIn("mix:u49_s42_h49w6", ids)
        self.assertEqual(len(stages), 200)
        self.assertEqual(sum(s["device"] == "gpu" for s in stages), 158)
        nets = [i for i in ids if i.startswith("fresh:train:")]
        self.assertEqual(len(nets), 70)
        final = stages[-1]
        self.assertIn("zml", final["argv"])
        self.assertEqual(len(final["needs"]), 52 + 4)

    def test_fresh_adapters_find_their_markers(self):
        for stage in table.build(FINAL):
            if stage.get("source") == "fresh" and stage.get("adapter"):
                text = table.script_path(stage).read_text()
                adapted = adapters.ADAPTERS[stage["adapter"]](text)
                compile(adapted, stage["script"], "exec")
                self.assertLess(len(adapted), len(text))

    def test_c36_table_from_raw_data(self):
        """c36: both anchor mixes, the three networks, 18 ranker students, fine-tunes, pools, f5."""
        stages = table.build(C36)
        ids = [s["id"] for s in stages]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(table.check(stages), [])
        self.assertIn("mix:a6_new4d_g125", ids)
        self.assertIn("mix:a6_new4d", ids)
        self.assertNotIn("fresh:f5corr_model", ids)
        for prefix, count in (
            ("fresh:net:", 3),
            ("fresh12:train:", 18),
            ("fresh12:teacher:", 5),
            ("fresh12:ft_k3:", 8),
            ("fresh12:ft_sync:", 5),
        ):
            self.assertEqual(sum(i.startswith(prefix) for i in ids), count, prefix)
        final = stages[-1]
        self.assertEqual(final["id"], "final:c36_fk3_f5pure5w85_pp5sync_w1820")
        self.assertIn("--future-anchor", final["argv"])
        self.assertTrue(final["python"].endswith("ranker/env/bin/python"))
        for stage in stages:
            if stage["id"].startswith("fresh12:teacher:"):
                # The average divides each dump by its member count in <dump>.n.
                dumps = [p for p in stage["needs"] if p.endswith(".npy")]
                counts = [p.removesuffix(".npy") + ".n" for p in dumps]
                assert sorted(stage["needs"]) == sorted(dumps + counts), stage["id"]
            if stage.get("source") == "fresh12" and stage.get("adapter"):
                text = table.script_path(stage).read_text()
                adapted = adapters.ADAPTERS[stage["adapter"]](text)
                compile(adapted, stage["script"], "exec")
                self.assertNotIn("Fv_ref", adapted)
                self.assertNotIn("= build_eval_pure22()", adapted)

    def test_c46a_and_c51b_tables_from_raw_data(self):
        """c46a (306 stages) and c51b_fut116 (328 stages): closed raw-to-parquet DAG with zero dangling inputs."""
        stages_46 = table.build(C46A)
        ids_46 = [s["id"] for s in stages_46]
        self.assertEqual(len(ids_46), len(set(ids_46)))
        self.assertEqual(table.check(stages_46), [])
        self.assertEqual(len(stages_46), 306)
        self.assertIn("fresh:multigap", ids_46)
        self.assertEqual(sum(i.startswith("fresh12:c46a_train:") for i in ids_46), 2)
        self.assertEqual(sum(i.startswith("fresh12:c46a_infer_k3:") for i in ids_46), 2)
        self.assertEqual(stages_46[-1]["id"], "final:c46a_ensk3_pure_add06")

        stages_51 = table.build(C51B)
        ids_51 = [s["id"] for s in stages_51]
        self.assertEqual(len(ids_51), len(set(ids_51)))
        self.assertEqual(table.check(stages_51), [])
        self.assertEqual(len(stages_51), 328)
        for prefix, count in (
            ("fresh12:c46a_train:", 2),
            ("fresh12:c46a_infer_k3:", 2),
            ("fresh12:zero_s1:", 9),
            ("fresh12:zero_s2:", 9),
        ):
            self.assertEqual(sum(i.startswith(prefix) for i in ids_51), count, prefix)
        final = stages_51[-1]
        self.assertEqual(final["id"], "final:c51b_warmC_p9_v33_a45_fut116")
        self.assertTrue(
            any(
                "zero_pairgraph_v33_s4_w1c/test_ema_4d_fr.npy" in p
                for p in final["needs"]
            )
        )

    def test_passports_cover_the_final_list(self):
        cfg = json.loads(FINAL.read_text())
        nets = fresh.load_nets()
        self.assertEqual(len(cfg["heads"]), 94)
        self.assertEqual(sum(n["final_weight"] for n in nets.values()), 94)
        for entry in set(cfg["heads"]):
            run, tag = entry.split(":")
            self.assertIn(tag, nets[run]["final_tags"])
            self.assertEqual(
                nets[run]["test_pred_md5"][tag], cfg["inputs_md5"]["heads"][entry]
            )
        for run, net in nets.items():
            if net["init"]:
                parent = nets[net["init"]["run"]]
                self.assertIn(net["init"]["checkpoint"], parent["checkpoints"], run)

    def test_passport_arguments_match_the_campaign_files(self):
        """The command lines saved on the pod parse to the same arguments as the passports."""
        records = json.loads((workdir.FRESH / "records.json").read_text())
        lines = records["fresh4_1118/src/camp_t.txt"].splitlines()
        lines += records["fresh5_1118/src/full5.jobs"].splitlines()
        for name in ("camp_gcd.sh", "camp_gic.sh"):
            lines += (workdir.FRESH / "fresh2_1117/src" / name).read_text().splitlines()
        nets = fresh.load_nets()
        compared = 0
        for line in lines:
            m = re.search(r"python src/(nn\d?\.py) (.*?)( >|$)", line)
            if not m:
                continue
            argv = shlex.split(m.group(2))
            name = argv[argv.index("--name") + 1]
            if name not in nets:
                continue  # an f2_eq46 head that the final does not use
            net = nets[name]
            parser = _trainer_parser(workdir.FRESH / net["root"] / net["script"])
            original = vars(parser.parse_args(argv))
            passport = vars(
                parser.parse_args(fresh.argv_of(net["args"], "work/fresh_1113"))
            )
            self.assertEqual(original, passport, name)
            compared += 1
        self.assertEqual(compared, 43)


def _trainer_parser(path):
    parser = argparse.ArgumentParser(add_help=False)
    types = {"int": int, "float": float, "str": str}
    for node in ast.walk(ast.parse(path.read_text())):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "add_argument"
            and node.args
        ):
            kw = {}
            for k in node.keywords:
                if k.arg == "type":
                    kw["type"] = types[k.value.id]
                else:
                    kw[k.arg] = ast.literal_eval(k.value)
            parser.add_argument(*[ast.literal_eval(a) for a in node.args], **kw)
    return parser


class WorkingFolder(unittest.TestCase):
    def test_setup_substitutes_every_original_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "competition"
            for split in ("train", "val", "test"):
                (data / split / "impressions").mkdir(parents=True)
            work = Path(tmp) / "work"
            info = workdir.setup(work, data)
            self.assertGreater(info["sources_copied"], 300)
            for stage in table.build(CANDIDATE):
                if "script" not in stage:
                    continue
                text = (work / "project" / stage["script"]).read_text()
                for original in (
                    workdir.ORIGINAL_PACKED,
                    workdir.ORIGINAL_DATA,
                    *workdir.ORIGINAL_HOMES,
                ):
                    self.assertNotIn(original, text, stage["script"])
            teacher = "vendor/original/upstream_v11/teacher_training_run.json"
            self.assertEqual(
                recipe(work, teacher),
                json.loads((REPO / teacher).read_text()),
            )
            for stage in table.build(FINAL):
                if stage.get("source") != "fresh":
                    continue
                text = (work / "fresh" / stage["root"] / stage["script"]).read_text()
                self.assertNotIn("/home/jovyan", text, stage["script"])
            for stage in table.build(C51B):
                if stage.get("source") != "fresh12":
                    continue
                text = (work / "fresh12" / stage["root"] / stage["script"]).read_text()
                self.assertNotIn("/home/jovyan", text, stage["script"])
            layout = json.loads((work / "final_layout.json").read_text())
            self.assertTrue(layout["zml"].startswith(str(work.resolve())))
            self.assertTrue(layout["cadg_predictions"].startswith(str(work.resolve())))
            self.assertTrue(layout["zero_predictions"].startswith(str(work.resolve())))
            with self.assertRaises(FileExistsError):
                workdir.setup(work, data)


if __name__ == "__main__":
    unittest.main()
