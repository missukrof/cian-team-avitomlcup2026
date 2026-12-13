# Print the architecture / input flags of a trained net (from out/nn_<net>/meta.json) as command-line arguments of nn_v7b.py, for re-scoring with --init.
# Usage: python meta_args.py <out dir of the net> [key]      with a key: print only that value (0 if absent)
import json, sys

a = json.load(open(f'{sys.argv[1]}/meta.json'))['args']
if len(sys.argv) > 2:
    print(a.get(sys.argv[2], 0))
    sys.exit(0)
K = [
    'arch',
    'd',
    'heads',
    'nh',
    'nc',
    'ffn',
    'istat',
    'fxn',
    'hstat',
    'cf',
    'simproj',
    'sp_x',
    'sp_cnt',
    'sp_gate',
    'sp_mlp',
    'sp_cc',
    'sp_z',
    'sp_bx',
    'sp_sh',
    'sp_cu',
    'sp_nobias',
    'sp_nofeat',
    'itower',
    'aux_ord',
    'aux_f5',
    'cset',
    'xf',
    'finx',
    'umem',
    'dom',
    'fxg',
    'ca2',
    'headx',
    'ctx',
]
print(' '.join(f'--{k} {a[k]}' for k in K if k in a))
