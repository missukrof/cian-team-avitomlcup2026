from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REG = Path(__file__).parent / 'bases.json'
_R = json.loads(REG.read_text())
EXTRA = _R['extra']
VIEWS = _R['views']
TEACHERS = _R['teachers']
BASES = {k: {**v, 'members': tuple(v['members'])} for k, v in _R['bases'].items()}
LAYERS = _R.get('layers', {})
NEW92 = BASES['92']['members']
CURRENT = max(BASES, key=lambda k: BASES[k]['public'])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def spec(base_id: str = CURRENT) -> tuple:
    b = BASES[base_id]
    return (tuple(b['members']), float(b['dose']), 0.0)


def layer(base_id: str):
    """the base's layer (column, weight, form) or None"""
    lay = BASES[base_id].get('layer')
    if not lay:
        return None
    return tuple(lay) if isinstance(lay[0], str) else tuple(tuple(t) for t in lay)


def use(z4, base_id: str = CURRENT):
    from submission_sweep import join_required_scores
    from base import scores

    b = BASES[base_id]
    z2 = z4.z2
    lay = layer(base_id)
    if lay and not getattr(z2, '_layers', None):
        z2._layers = set()
    for one in z4.layers_of(lay):
        if one[0] in z2._layers:
            continue
        prev_l = z2.extend

        def extend_l(d, suffix, fm_name, _prev=prev_l, _col=one[0]):
            d = _prev(d, suffix, fm_name)
            if _col not in d.columns:
                d = join_required_scores(d, scores(str(ROOT / LAYERS[_col].format(suffix)), 'score', _col), _col)
            return d

        z2.extend = extend_l
        z2._layers.add(one[0])
    z4.LAYER = lay
    need = [m for m in b['members'] if m in EXTRA and m not in z2.POOL]
    if need:
        prev = z2.extend

        def extend(d, suffix, fm_name, _prev=prev, _need=tuple(need)):
            d = _prev(d, suffix, fm_name)
            for m in _need:
                if m not in d.columns:
                    d = join_required_scores(d, scores(str(ROOT / EXTRA[m].format(suffix)), 'score', m), m)
            return d

        z2.extend = extend
        z2.POOL = tuple(z2.POOL) + tuple(need)
        z4.POOL = z2.POOL
    z4.BASE = spec(base_id)
    z4.FILE92, z4.SHA92, z4.BASE_NAME = ROOT / b['file'], b['sha'], f'#{base_id}'
    return z4.BASE


if __name__ == '__main__':
    bad = 0
    for k, b in BASES.items():
        p = ROOT / b['file']
        ok = p.exists() and sha256(p) == b['sha']
        bad += not ok
        print(
            f'#{k}{" (current)" if k == CURRENT else ""}: members {list(b["members"])} dose {b["dose"]} layer {b.get("layer")} '
            f'Public {b["public"]:.7f} {b["insight"]} file {b["file"]} sha {"OK" if ok else "MISMATCH / MISSING"}'
        )
    for col, pat in LAYERS.items():
        for s in ('val', 'val_k4', 'val_k7', 'test'):
            p = ROOT / pat.format(s)
            print(f'layer {col} {s}: {"OK" if p.exists() else "MISSING"} {p.relative_to(ROOT)}')
    sys.exit(1 if bad else 0)
