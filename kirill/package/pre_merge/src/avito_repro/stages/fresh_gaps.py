"""Four steps of the fresh branch whose code was run inline on the pod and not saved.

python -m avito_repro.stages.fresh_gaps hist_items DATA
python -m avito_repro.stages.fresh_gaps prev2t     DATA
python -m avito_repro.stages.fresh_gaps tr400_sel  DATA
python -m avito_repro.stages.fresh_gaps clean_mask DATA

DATA is <work>/fresh/fresh_1113/data. Each function is a reconstruction checked against the
saved file on the pod (docs/FINAL.md):
- tr400_sel: bit-identical (verified);
- hist_items: hist_items_u.npy and hist_items_cnt.npy bit-identical (verified 19.11);
- prev2t: train bit-identical; val/test differ by 1 fp16 ulp in 151 of about 60 M values;
- clean_mask: equal to the saved mask (verified 30.11).
"""

import sys
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
TRAIN_FEEDS = 3151208


def hist_items(data):
    ids = np.concatenate([np.load(data / s / "h_item_id.npy") for s in SPLITS])
    u, c = np.unique(ids, return_counts=True)
    np.save(data / "hist_items_u.npy", u.astype(np.int32))
    np.save(data / "hist_items_cnt.npy", c.astype(np.int64))
    print("hist items", len(u), "events", int(c.sum()), flush=True)


def prev2t(data):
    for s in SPLITS:
        x = np.load(data / "feat" / f"{s}_prev2.npy").astype(np.float32)
        np.save(
            data / "feat" / f"{s}_prev2t.npy",
            (np.sign(x) * np.log1p(np.abs(x))).astype(np.float16),
        )
        print(s, x.shape, flush=True)


def tr400_sel(data):
    n = len(np.load(data / "train" / "M.npy", mmap_mode="r"))
    if n != TRAIN_FEEDS:
        raise ValueError(f"train has {n} feeds, expected {TRAIN_FEEDS}")
    sel = np.sort(np.random.default_rng(0).choice(n, 400000, replace=False))
    np.save(data / "feat" / "tr400_sel.npy", sel)
    print("tr400_sel", len(sel), flush=True)


def clean_mask(data: Path) -> None:
    """Val feeds without a link to a later feed of val or test: the same user (leak.id_links)
    or the same five history items (leak.ngram_links). The val metric of ev5 uses only them."""
    sys.path.insert(0, str(data.parent / "src"))
    import leak

    val, test = leak.load("val"), leak.load("test")
    joint = {
        k: np.concatenate([np.asarray(val[k]), np.asarray(test[k])])
        for k in ("feed_id", "ts", "user_id", "M", "H", "h_item_id")
    }
    joint["coff"] = np.r_[0, np.cumsum(joint["M"])]
    joint["hoff"] = np.r_[0, np.cumsum(joint["H"])]
    links = leak.id_links(joint)
    for a, later in leak.ngram_links(joint).items():
        links.setdefault(a, set()).update(later)
    n = len(val["M"])
    clean = np.ones(n, bool)
    clean[[a for a in links if a < n]] = False
    np.save(data / "feat" / "val_clean_feed_mask.npy", clean)
    print("val feeds", n, "linked", int((~clean).sum()), flush=True)


STEPS = {
    "hist_items": hist_items,
    "prev2t": prev2t,
    "tr400_sel": tr400_sel,
    "clean_mask": clean_mask,
}


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in STEPS:
        raise SystemExit(__doc__)
    STEPS[sys.argv[1]](Path(sys.argv[2]))


if __name__ == "__main__":
    main()
