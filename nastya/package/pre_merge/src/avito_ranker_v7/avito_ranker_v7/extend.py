from __future__ import annotations

import argparse
import sys

import torch

from avito_ranker_v2 import common as C

from .model import HCR


def pad_inputs(state: dict, cfg: dict, k: int) -> tuple[dict, dict]:
    if k < 1:
        raise SystemExit('--pad_x: a positive number of new inputs')
    if cfg.get('syn_col'):
        raise SystemExit(
            'the model reads the synthetic-feed flag as its last input: new inputs cannot be appended after it'
        )
    w = state['x_mlp.0.weight']
    if w.shape[1] != cfg['n_x']:
        raise SystemExit(f'x_mlp.0.weight has {w.shape[1]} inputs, the config says {cfg["n_x"]}')
    state = dict(state)
    state['x_mlp.0.weight'] = torch.cat([w, torch.zeros(w.shape[0], k, dtype=w.dtype)], 1)
    return state, {**cfg, 'n_x': int(cfg['n_x']) + k}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(
        prog='python -m avito_ranker_v7.extend',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('--src', required=True, help='snapshot tag: artifacts/model_<src>.pt (e.g. h7_s0_c3)')
    ap.add_argument(
        '--name', required=True, help='writes artifacts/pre_<name>.pt - the --pre_from TAG of the continued run'
    )
    ap.add_argument(
        '--pad_x', type=int, default=0, help='add this many zero-weight inputs per candidate (a store view with xs.npy)'
    )
    a = ap.parse_args(argv)
    obj = torch.load(C.ART / f'model_{a.src}.pt', map_location='cpu', weights_only=False)
    if obj.get('adapt'):
        raise SystemExit(f'model_{a.src}.pt was fitted on val labels ({obj["adapt"]}): not a start for a training run')
    out = C.art(f'pre_{a.name}.pt')
    if out.exists():
        raise SystemExit(f'{out.name} exists - nothing is overwritten')
    HCR.from_cfg(obj['cfg']).load_state_dict(obj['state'])
    if a.pad_x != 0:
        obj = {**obj, **dict(zip(('state', 'cfg'), pad_inputs(obj['state'], obj['cfg'], a.pad_x)))}
        HCR.from_cfg(obj['cfg']).load_state_dict(obj['state'])
    torch.save(
        {
            'state': obj['state'],
            'steps': 0,
            'nce': float('nan'),
            'from_snapshot': a.src,
            'cfg': obj['cfg'],
            'pad_x': int(a.pad_x),
        },
        out,
    )
    c = obj['cfg']
    if a.pad_x:
        print(
            f'{a.pad_x} zero-weight inputs added: {c["n_x"] - a.pad_x} -> {c["n_x"]} per candidate; run with a store view that has xs.npy'
        )
    print(
        f'{out.name}: the weights of model_{a.src}.pt (d {c["d"]}, {c["enc"]}+{c["dec"]} blocks). Continue with the SAME model '
        f'flags: --d {c["d"]} --heads {c["heads"]} --enc {c["enc"]} --dec {c["dec"]}'
        + (' --stats' if c.get('stats') else '')
        + f' --pre_from {a.name} --pre_steps 0'
    )
    return {'file': str(out), 'cfg': c}


if __name__ == '__main__':
    sys.exit(0 if main() is not None else 1)
