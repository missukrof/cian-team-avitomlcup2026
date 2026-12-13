import os
from pathlib import Path

BEST = Path(__file__).resolve().parents[1]
SRC = BEST / 'src'
_ART = Path(
    os.environ.get('NASTYA_ART') or Path(os.environ.get('ARTIFACTS_ROOT') or BEST.parents[4]) / 'nastya/package'
)
DATA = _ART / 'pre_merge/best-solution'
INPUTS = DATA / 'inputs'
RAW = INPUTS / 'raw'
STORE = INPUTS / 'store'
SAMPLE = INPUTS / 'sample_submission.parquet'
SCORES = INPUTS / 'scores'
OUTPUTS = BEST / 'outputs'
WORK = BEST / 'work'
REFERENCE = DATA / 'reference'

FINAL6 = OUTPUTS / 'final6.parquet'
FINAL6_AUDIT = OUTPUTS / 'final6_audit.json'
FINAL = OUTPUTS / 'final6_anonlink.parquet'
ANON_MASK = WORK / 'anonlink_mask_test.npz'
ANON_CACHE = WORK / 'home/anonlink_cache'

REF_FINAL6 = REFERENCE / 'final6_submitted.parquet'
REF_FINAL6_AUDIT = REFERENCE / 'final6_audit.json'
REF_FINAL = REFERENCE / 'final6_anonlink_submitted.parquet'
REF_ANON_MASK = REFERENCE / 'anonlink_mask_test_from_diff.npz'
