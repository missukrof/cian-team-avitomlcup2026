"""Source adapters: the part of a research script that builds its outputs, without the part
that compares them with scores of already trained lines.

The original scripts are not edited. An adapter takes the text of a copied script and returns
the text that a stage runs. Each adapter fails if the script no longer has the expected marker.
"""


def _require(text, marker, name):
    if marker not in text:
        raise ValueError(f"{name}: marker not found: {marker!r}")


def _find_any(text, markers, name):
    for marker in markers:
        if marker in text:
            return marker
    raise ValueError(f"{name}: marker not found: {markers[0]!r}")


def future_model(text):
    """leak_train{3,4,5}.py: train the trees and save the adjustments; stop before the val study."""
    marker = _find_any(text, ("nf = len(va);", "nf = len(va)\n"), "future_model")
    return text.split(marker)[0]


def f5_buckets(text):
    """f5_ext.py: only the bucket of every val and test row by the next show of the item."""
    start, end = "sch = pq.read_schema", "b6 = np.where"
    _require(text, start, "f5_buckets")
    _require(text, end, "f5_buckets")
    head = (
        "import glob, json, os, sys, time\n"
        "import numpy as np\n"
        "import pyarrow as pa\n"
        "import pyarrow.parquet as pq\n"
        "import pyarrow.compute as pc\n"
        "import blend as B\n"
        "from train_nn import Split\n"
        "DATA = B.DATA\n"
        "va = Split('val')\n"
        "def log(*args): print(*args, flush=True)\n"
    )
    tail = (
        "\nnp.save('research_fable/f5_bucket_ext_val.npy', bE_v)\n"
        "np.save('research_fable/f5_bucket_ext_test.npy', bE_t)\n"
    )
    return head + text[text.index(start) : text.index(end)] + tail


def future_features(text):
    """fut_X.py: drop the comparison with the feature matrix of the future model."""
    prefix = 'ref = np.load("research_fable/leak4_X_val.npy")'
    _require(text, prefix, "future_features")
    return "\n".join(x for x in text.splitlines() if not x.startswith(prefix)) + "\n"


def item_table(text):
    """p17_cover.py: only the table of item ids (and mean f1-f5) of all candidates."""
    drop = 'pf = np.load(f"{OUT}/l_last2_perfeed.npz")'
    end = "# ---------- (2) history coverage"
    _require(text, drop, "item_table")
    _require(text, end, "item_table")
    text = text.split(end)[0]
    lines = [x for x in text.splitlines() if not x.startswith(drop)]
    # The original refuses to run twice by its report file; the stage marker does that here.
    lines = [x for x in lines if "p17_cover.json" not in x]
    lines = [
        x.replace('open(f"{OUT}/p17_cover.log", "x")', "sys.stdout") for x in lines
    ]
    return "\n".join(lines) + "\n"


def leak_model(text):
    """assemble_f2.py: only the leak model `ml` and its per-feed z-score on test (zml).

    In the final blend the f2_eq46 heads cancel: st[m] = zml[m] + 0.1 * bt[m]. So the stage
    trains `ml` exactly as assemble_f2.py does and saves zml over all test rows (0 outside m).
    """
    start = _find_any(text, ("Ktr=np.load", "Ktr = np.load"), "leak_model")
    end = _find_any(text, ("sv,mv=override", "sv, mv = override"), "leak_model")
    w_marker = _find_any(text, ("W=", "W = "), "leak_model")
    head_end = text.index(w_marker)
    head = (
        text[: text.index("import numpy")]
        + "import numpy as np, lightgbm as lgb\n"
        + text[head_end : text.index("\n", head_end) + 1]
        + 'Kt=np.load(f"{D}/feat/test_v1_K.npy")\n'
    )
    tail = (
        "zml,mt=override(np.zeros(len(Kt)),'test',Kt,None)\n"
        'np.save(f"{D}/leak/test_zml.npy",zml)\n'
        "print('zml rows',int(mt.sum()),flush=True)\n"
    )
    return head + text[text.index(start) : text.index(end)] + tail


def f5corr_model(text):
    """f5corr.py: train the f5 correction on train worlds and save the model; stop before
    the part that applies it to an older submission (the final blend applies it)."""
    marker = "# ---- apply to val"
    _require(text, marker, "f5corr_model")
    return text.split(marker)[0]


def _cut(text: str, start: str, end: str, name: str) -> str:
    """Text without the part from marker start up to (not including) marker end."""
    _require(text, start, name)
    _require(text, end, name)
    head, rest = text.split(start, 1)
    return head + end + rest.split(end, 1)[1]


def f5corr_pure(text: str) -> str:
    """agy/train_f5corr_pure.py: train the seed-7 model of c36 and save it; drop the check of the
    features against a file of fresh4 and the evaluation inside an older blend that follows."""
    text = _cut(text, "# Sanity check world_feats_fast", "def ctx_pure(", "f5corr_pure")
    marker = _find_any(text, ('fnames = ["d_next"', 'fnames = [\n    "d_next"'), "f5corr_pure")
    return text.split(marker)[0]


def f5corr_pure5w(text: str) -> str:
    """agy/train_f5corr_pure5w.py: train and save the models of seeds 17-47; drop the scoring of
    val and test, which reads the seed-7 model and the caches of the blend."""
    name = "f5corr_pure5w"
    text = _cut(
        text,
        "    val22, tst22 = build_eval_pure22()",
        "    for seed in WORLD_SEEDS[1:]:",
        name,
    )
    for line in (
        "        val_sum += model.predict(val22, num_threads=4)\n",
        "        tst_sum += model.predict(tst22, num_threads=4)\n",
    ):
        _require(text, line, name)
        text = text.replace(line, "")
    end = _find_any(
        text, ("if __name__ == '__main__':", 'if __name__ == "__main__":'), name
    )
    return _cut(
        text,
        "    val_5w = val_sum / len(WORLD_SEEDS)",
        end,
        name,
    )


ADAPTERS = {
    "future_model": future_model,
    "f5_buckets": f5_buckets,
    "future_features": future_features,
    "item_table": item_table,
    "leak_model": leak_model,
    "f5corr_model": f5corr_model,
    "f5corr_pure": f5corr_pure,
    "f5corr_pure5w": f5corr_pure5w,
}
