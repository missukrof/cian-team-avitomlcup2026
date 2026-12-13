"""Final blends c_noG_u49, c10 and c36: the manifests and the arithmetic that needs neither polars nor LightGBM."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from avito_repro.final import build
from avito_repro.final.layout import FinalLayout


REPO = Path(__file__).resolve().parents[1]
CONFIG_NOG = REPO / "configs/final/c_noG_u49.json"
CONFIG_C10 = REPO / "configs/final/c10_c1h7d0_b04.json"
CONFIG_C36 = REPO / "configs/final/c36_fk3_f5pure5w85_pp5sync_w1820.json"
CONFIG_C46A = REPO / "configs/final/c46a_ensk3_pure_add06.json"
CONFIG_C51B = REPO / "configs/final/c51b_warmC_p9_v33_a45_fut116.json"
NETWORK_HEADS = ["h811_full/final:ema", "h702_match2:ema", "d0_ctrl:ema"]


def mix_md5(path: str) -> str:
    """md5 of the anchor parquet that the mix manifest of the repository writes."""
    return json.loads((REPO / path).read_text())["reference"]["submission_md5"]


def plain_layout(folder: Path) -> FinalLayout:
    """Layout whose required paths all point to one temporary folder."""
    return FinalLayout(run_roots=(folder,), fresh_data=folder, sample_submission=folder)


class ManifestNoG(unittest.TestCase):
    def test_manifest(self) -> None:
        config = build.load_config(CONFIG_NOG)
        assert len(config["heads"]) == 94
        assert len(set(config["heads"])) == 52
        assert set(config["inputs_md5"]["heads"]) == set(config["heads"])
        assert (
            len([head for head in config["heads"] if head.startswith("full5_")]) == 48
        )
        assert config["constants"] == (
            {
                "position_weight": 0.25,
                "override_step": 0.1,
                "hasf_anchor": 0.3,
                "hasf_mine": 0.7,
                "wmix": 0.5,
                "lam": 0.5384615,
                "z_eps": 1e-12,
            }
        )
        assert (
            config["reference"]["submission_md5"] == "b3e88419c1ddd3107ee0f9198f4717c9"
        )
        assert (REPO / config["anchor_mix"]).is_file()

    def test_world_feats_source_is_frozen(self) -> None:
        text = build.WORLD_FEATS_SOURCE.read_text()
        begin = text.index("def world_feats")
        assert begin < text.index("names=json.load", begin)


class ManifestC10(unittest.TestCase):
    def test_manifest(self) -> None:
        config = build.load_config(CONFIG_C10)
        base = build.load_config(CONFIG_NOG)
        assert config["heads"] == base["heads"]
        assert config["constants"] == base["constants"]
        assert config["networks"] == [
            {"heads": [head], "beta": 0.04} for head in NETWORK_HEADS
        ]
        covered = set(config["heads"]) | set(NETWORK_HEADS)
        assert set(config["inputs_md5"]["heads"]) == covered
        assert set(config["head_origin"]) == covered
        assert (
            config["reference"]["submission_md5"] == "6a0a92230fd00303a71d9844bcf97833"
        )
        assert config["inputs_md5"]["anchor"] == mix_md5(config["anchor_mix"])

    def test_anchor_manifest(self) -> None:
        config = build.load_config(CONFIG_C10)
        mix = json.loads((REPO / config["anchor_mix"]).read_text())
        runs = [run for line in mix["lines"] for run in line["runs"]]
        assert len(runs) == 94
        assert len(set(runs)) == 94


class ManifestC36(unittest.TestCase):
    def test_manifest(self) -> None:
        config = build.load_config(CONFIG_C36)
        c10 = build.load_config(CONFIG_C10)
        assert config["heads"] == c10["heads"]
        assert config["inputs_md5"]["heads"] == c10["inputs_md5"]["heads"]
        assert config["networks"] == [{"heads": NETWORK_HEADS, "beta": 0.04}]
        assert config["constants"] == {**c10["constants"], "lam": 0.85}
        assert [(pool["name"], pool["weight"]) for pool in config["pools"]] == [
            ("g13", 0.18),
            ("ppool5_sync", 0.2),
        ]
        assert (
            config["reference"]["submission_md5"] == "4de4868d9e900017a4b15666cb11e02a"
        )
        assert config["reference"]["public"] == 0.40178092

    def test_inputs_are_pinned(self) -> None:
        config = build.load_config(CONFIG_C36)
        expected = config["inputs_md5"]
        assert set(expected["f5corr_models"]) == set(config["f5corr_models"])
        pool = config["pools"][1]
        member_files = {
            f"nn_{member}_{pool['tag']}_test.npy" for member in pool["members"]
        }
        assert set(expected["ranker_predictions"]) == member_files
        assert set(expected["pool_scores"]) == {config["pools"][0]["scores"]}
        assert expected["anchor"] == mix_md5(config["anchor_mix"])
        assert expected["future_anchor"] == mix_md5(config["future_anchor_mix"])

    def test_anchor_differs_only_in_gamma(self) -> None:
        config = build.load_config(CONFIG_C36)
        anchor = json.loads((REPO / config["anchor_mix"]).read_text())
        future_anchor = json.loads((REPO / config["future_anchor_mix"]).read_text())
        assert anchor["lines"] == future_anchor["lines"]
        assert anchor["correction"] == {**future_anchor["correction"], "gamma": 1.25}

    def test_super_feats_source_is_frozen(self) -> None:
        assert "def build_super_feats(" in build.SUPER_FEATS_SOURCE.read_text()


class ManifestC46aAndC51b(unittest.TestCase):
    def test_c46a_manifest(self) -> None:
        config = build.load_config(CONFIG_C46A)
        c36 = build.load_config(CONFIG_C36)
        assert config["heads"] == c36["heads"]
        assert config["pools"] == c36["pools"]
        assert config["cadg_pool"]["weight"] == 0.06
        assert [m["name"] for m in config["cadg_pool"]["members"]] == [
            "tabr_conv_v2",
            "cadg_v1",
        ]
        assert set(config["inputs_md5"]["cadg_predictions"]) == {
            "tabr_conv_v2/test_pred_ema_k3.npy",
            "k3/test_pred_ema_k3.npy",
        }
        assert config["reference"]["public"] == 0.40192137

    def test_c51b_manifest(self) -> None:
        config = build.load_config(CONFIG_C51B)
        c46a = build.load_config(CONFIG_C46A)
        assert config["cadg_pool"] == c46a["cadg_pool"]
        convex = config["convex_blend"]
        assert convex["name"] == "WarmC_p9_v33"
        assert convex["alpha"] == 0.45
        assert convex["preserve_future"] is True
        assert len(convex["members"]) == 9
        expected_zero = {f"{m}/{convex['file']}" for m in convex["members"]}
        assert set(config["inputs_md5"]["zero_predictions"]) == expected_zero
        assert (
            config["reference"]["submission_md5"] == "ae0f0a3d5fb80efa3ecf7a139624b22b"
        )
        assert config["reference"]["scores_md5"] == "b76c480b08086fe385c903dc001ebb0a"
        assert config["reference"]["public"] == 0.4042396924

    def test_apply_top_layers_preserves_future_feeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cadg_dir = root / "cadg"
            zero_dir = root / "zero"
            (cadg_dir / "tabr_conv_v2").mkdir(parents=True)
            (cadg_dir / "cadg_v1").mkdir(parents=True)
            (zero_dir / "m1").mkdir(parents=True)
            (zero_dir / "m2").mkdir(parents=True)
            np.save(
                cadg_dir / "tabr_conv_v2/test_pred_ema_k3.npy",
                np.array([[1, 0], [2, 0], [4, 0], [3, 0], [1, 0]], dtype=np.float32),
            )
            np.save(
                cadg_dir / "cadg_v1/test_pred_ema_k3.npy",
                np.array([[0, 0], [3, 0], [5, 0], [2, 0], [4, 0]], dtype=np.float32),
            )
            np.save(
                zero_dir / "m1/test_ema_4d_fr.npy",
                np.array([1.0, 2.0, 4.0, 10.0, 20.0], dtype=np.float32),
            )
            np.save(
                zero_dir / "m2/test_ema_4d_fr.npy",
                np.array([2.0, 3.0, 5.0, 20.0, 10.0], dtype=np.float32),
            )
            layout = FinalLayout(
                run_roots=(root,),
                fresh_data=root,
                sample_submission=root,
                cadg_predictions=cadg_dir,
                zero_predictions=zero_dir,
            )
            feed_idx = np.array([0, 0, 0, 1, 1], dtype=np.int64)
            rows = build.Rows(
                keys=np.column_stack([feed_idx, np.arange(5)]),
                feed_ids=feed_idx.astype(np.int32),
                feeds=build.Feeds(feed_idx),
                future=np.array([False, False, False, True, True]),
            )
            base_c36 = np.array([0.2, 0.5, 0.9, -0.7, 0.7], dtype=np.float64)
            cfg = {
                "cadg_pool": {
                    "name": "ens_k3",
                    "weight": 0.06,
                    "position_weight": 0.25,
                    "z_eps": 1e-6,
                    "members": [
                        {
                            "name": "tabr_conv_v2",
                            "file": "tabr_conv_v2/test_pred_ema_k3.npy",
                            "weight": 0.5,
                        },
                        {
                            "name": "cadg_v1",
                            "file": "cadg_v1/test_pred_ema_k3.npy",
                            "weight": 0.5,
                        },
                    ],
                },
                "convex_blend": {
                    "name": "WarmC_p9_v33",
                    "alpha": 0.45,
                    "z_eps": 1e-6,
                    "round_base_float32": True,
                    "preserve_future": True,
                    "file": "test_ema_4d_fr.npy",
                    "members": ["m1", "m2"],
                },
            }
            out = build.apply_top_layers(layout, cfg, rows, base_c36)
            assert rows.feeds.constant_feeds(out) == 0
            # Future feed (rows 3, 4) keeps exact float32 c46a/c36 values (never zeroed).
            np.testing.assert_allclose(out[3:], base_c36[3:].astype(np.float32))
            # Non-future feed (rows 0..2) differs from pure base_c36.
            assert not np.allclose(out[:3], base_c36[:3])


class Arithmetic(unittest.TestCase):
    def test_feed_z_score(self) -> None:
        feed_index = np.array([0, 0, 0, 1, 1, 2])
        values = np.array([1.0, 2.0, 3.0, 5.0, 5.0, 7.0])
        scores = build.Feeds(feed_index).z(values)
        np.testing.assert_allclose(
            scores[:3], [-1.224744871391589, 0.0, 1.224744871391589]
        )
        np.testing.assert_array_equal(scores[3:], [0.0, 0.0, 0.0])

    def test_ensemble_z_of_one_head(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "run").mkdir()
            prediction = np.array(
                [[1, 0], [2, 0], [4, 0], [5, 0], [7, 0]], dtype=np.float32
            )
            np.save(folder / "run/test_pred_ema.npy", prediction)
            feeds = build.Feeds(np.array([0, 0, 0, 1, 1]))
            got = build.ensemble_z(feeds, plain_layout(folder), ["run:ema"], 0.25)
            want = feeds.z(feeds.z(feeds.z(prediction[:, 0].astype(np.float64))))
            np.testing.assert_array_equal(got, want)

    def test_head_score_and_lookup_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "a", Path(tmp) / "b"]
            for root, value in zip(roots, (1.0, 9.0)):
                (root / "run").mkdir(parents=True)
                np.save(
                    root / "run/test_pred_best.npy",
                    np.array([[value, 4.0]], dtype=np.float32),
                )
            layout_path = Path(tmp) / "layout.json"
            layout_path.write_text(
                json.dumps(
                    {
                        "run_roots": [str(root) for root in roots],
                        "fresh_data": tmp,
                        "sample_submission": tmp,
                    }
                )
            )
            layout = FinalLayout.load(layout_path)
            assert layout.anchor is None
            path = layout.head_file(*build.split_head("run"))
            assert path == roots[0] / "run/test_pred_best.npy"
            assert build.head_score(path, 0.25).tolist() == [2.0]
            try:
                layout.head_file("other", "best")
            except FileNotFoundError:
                return
            raise AssertionError(
                "a run absent from every root must raise FileNotFoundError"
            )

    def test_check_inputs_reports_changed_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "same.npy").write_bytes(b"same")
            (folder / "changed.npy").write_bytes(b"changed")
            same = hashlib.md5(b"same").hexdigest()
            config = {
                "inputs_md5": {"fresh_data": {"same.npy": same, "changed.npy": same}}
            }
            mismatch = build.check_inputs(plain_layout(folder), config)
            assert mismatch == {
                "fresh_data/changed.npy": hashlib.md5(b"changed").hexdigest()
            }


if __name__ == "__main__":
    unittest.main()
