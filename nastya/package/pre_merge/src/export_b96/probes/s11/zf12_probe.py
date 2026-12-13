import argparse
import importlib.util
import json
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('zf4', HERE / 'zf4_probe.py')
z4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z4)
z2 = z4.z2
from base import ROOT, scores
from submission_sweep import join_required_scores

EXTRA = {
    'e8': 'e8_results_2026-11-24/x/e5_e8_s80_{}.parquet',
    'e8j': 'e8_results_2026-11-24/x/e5j_e8_s80_{}.parquet',
    'e8c': 'e8_results_2026-11-24/x/e5c_e8_s80_{}.parquet',
    'e9': 'e9_results_2026-11-24/x/e5_e9_s29_{}.parquet',
    'e9j': 'e9_results_2026-11-24/x/e5j_e9_s29_{}.parquet',
    'e9c': 'e9_results_2026-11-24/x/e5c_e9_s29_{}.parquet',
    's10': 's10_results_2026-11-24/x/e5_s10_s70_{}.parquet',
    's10j': 's10_results_2026-11-24/x/e5j_s10_s70_{}.parquet',
    's10c': 's10_results_2026-11-24/x/e5c_s10_s70_{}.parquet',
    's9b': 's9_results_s61/x/e4_s9_s61_{}.parquet',
    'g1b': 'l4_g1mw_2026-11-22/stats_calibrated_g1p5_s54/e4_stats_calibrated_g1p5_s54_{}.parquet',
    'intent': 'in0_results/x/e4_e7_intent_s64_{}.parquet',
    'cal64': 'in0_results/x/e4_stats_calibrated_s64_{}.parquet',
}
NEW = z4.NEW
_extend = z2.extend


def extend(d, suffix, fm_name):
    d = _extend(d, suffix, fm_name)
    for col, pat in EXTRA.items():
        d = join_required_scores(d, scores(str(ROOT / pat.format(suffix)), 'score', col), col)
    return d


z2.extend = extend
z2.POOL = tuple(z2.POOL) + tuple(EXTRA)
z4.POOL = z2.POOL
E8_FOR = ('e8', 'e7v3j', 's9', 'dro')
z4.FIXED = {
    '+e9j': (NEW + ('e9j',), 0.65, 0.0),
    '+intent': (NEW + ('intent',), 0.65, 0.0),
    '+intent+e9j': (NEW + ('intent', 'e9j'), 0.65, 0.0),
    '+intent+e9j+e7v2j': (NEW + ('intent', 'e9j', 'e7v2j'), 0.65, 0.0),
    '+intent+cal64': (NEW + ('intent', 'cal64'), 0.65, 0.0),
    'e8<-e7v3': (E8_FOR, 0.65, 0.0),
    'e8,e8j<-e7v3,e7v3j': (('e8', 'e8j', 's9', 'dro'), 0.65, 0.0),
    '+e8+intent': (NEW + ('e8', 'intent'), 0.65, 0.0),
    '+fam': (NEW + ('s9b', 'g1', 'g1b', 'intent', 'e9j'), 0.65, 0.0),
}
z4.OUT_JSON = HERE / f'zf12_probe_{date.today()}.json'


def verdict():
    res = json.loads(z4.OUT_JSON.read_text())
    pick = res.get('pick')
    if not pick:
        print('ZF-12 verdict: NO FILE - #92 stays')
        return
    v = res['variants'][pick]
    send = v['z_gain'] >= 1.0 and res['honest_min'][pick] > 0
    print(
        f'ZF-12 verdict: pick {pick} (members {v["members"]}, dose {v["dose"]}); z {v["z_gain"]:+.2f}, honest min {res["honest_min"][pick]:+.6f}'
        f' -> {"SEND" if send else "BUILD ONLY, do not send (z < 1 or honest min <= 0)"}'
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--judge', action='store_true')
    ap.add_argument('--build', default='')
    a = ap.parse_args()
    if a.selfcheck:
        z4.selfcheck()
    if a.judge:
        z4.judge()
        verdict()
    if a.build:
        z4.build(a.build)
