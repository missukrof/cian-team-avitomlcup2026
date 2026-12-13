import sys

sys.path.insert(0, 're')
from stackjudge import *

d = {rg: NA[rg] - ndcg(B[rg]) for rg in RG}
print('alt05 - #96:', fmt(summary(d)))
print(
    'levels alt05:',
    {rg: round(wm(NA[rg], rg), 5) for rg in RG},
    '| weight range pub',
    W['pub'][keep].min().round(2),
    W['pub'][keep].max().round(2),
    'priv',
    W['priv'][keep].min().round(2),
    W['priv'][keep].max().round(2),
)
