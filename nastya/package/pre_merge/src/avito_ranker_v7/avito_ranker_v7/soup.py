from __future__ import annotations

import argparse
import json
import sys

import polars as pl
import torch

from avito_ranker_v2 import common as C
from avito_ranker_v2.infer import pick_device
from avito_ranker_v2.model import Store, store_kwargs

from . import train as T
from .model import HCR


def average(tags: list[str]) -> tuple[dict, dict]:
    """(averaged state, cfg) of the snapshots model_<tag>.pt"""
    objs = [torch.load(C.ART / f'model_{t}.pt', map_location='cpu', weights_only=False) for t in tags]
    for t, o in zip(tags, objs):
        if o.get('adapt'):
            raise SystemExit(
                f'model_{t}.pt was fitted on val labels ({o["adapt"]}): not a member of a soup judged on val'
            )
    cfg = objs[0]['cfg']
    if any(o['cfg'] != cfg for o in objs) or any(o['state'].keys() != objs[0]['state'].keys() for o in objs):
        raise SystemExit('the snapshots differ in configuration or parameter names - not one line')
    state = {}
    for k, v in objs[0]['state'].items():
        state[k] = (
            torch.stack([o['state'][k].double() for o in objs]).mean(0).to(v.dtype)
            if v.is_floating_point()
            else v.clone()
        )
    return state, cfg


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='python -m avito_ranker_v7.soup', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--tags', nargs='+', required=True, help='snapshot tags: artifacts/model_<tag>.pt')
    ap.add_argument('--name', required=True, help='tag of the soup')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--amp', default='off', choices=['off', 'bf16'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--score_test', action='store_true')
    a = ap.parse_args(argv)
    if a.name in a.tags:
        raise SystemExit('--name must differ from the member tags')
    state, cfg = average(a.tags)
    dev = pick_device(a.device)
    model = HCR.from_cfg(cfg)
    model.load_state_dict(state)
    model = model.to(dev).eval()
    T.save_model(model, cfg, C.art(f'model_{a.name}.pt'))
    kw = store_kwargs(cfg)
    va = Store(C.STORE / 'val', cfg['lmax'], **kw)
    kp = C.ART / 'key8_val.parquet'
    key = pl.read_parquet(kp) if kp.exists() else None
    out = {'members': {}, 'soup': T.evaluate(model, va, dev, a.amp, key, workers=a.workers)}
    for t in a.tags:
        m, _ = T.load_model(t, dev)
        out['members'][t] = T.evaluate(m, va, dev, a.amp, key, workers=a.workers)
        del m
    best = max(out['members'], key=lambda t: out['members'][t].get('mean', 0.0))
    out['best_member'] = best
    out['soup_minus_best'] = round(out['soup'].get('mean', 0.0) - out['members'][best].get('mean', 0.0), 5)
    C.art(f'result_{a.name}.json').write_text(json.dumps({**vars(a), **out, 'cfg': cfg}, indent=1))
    for t, r in out['members'].items():
        print(f'member {t}: A {r.get("A")} B {r.get("B")} mean {r.get("mean")}', flush=True)
    print(
        f'SOUP {a.name} of {len(a.tags)}: A {out["soup"].get("A")} B {out["soup"].get("B")} mean {out["soup"].get("mean")} '
        f'({out["soup_minus_best"]:+.5f} to the best member {best})',
        flush=True,
    )
    if a.score_test:
        T.write_scores(
            model, a.name, {'val': va, 'test': Store(C.STORE / 'test', cfg['lmax'], **kw)}, dev, a.amp, print, a.workers
        )
    return out


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
