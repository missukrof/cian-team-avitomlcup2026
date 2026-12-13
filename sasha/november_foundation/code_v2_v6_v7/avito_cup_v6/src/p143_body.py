RS2 = 'v6k_x2_cat5ld4ssl_pd045_drop00_h_s104 v6k_x2_cat5ld4ssl_pd045_drop00_h_s105'.split()
frs2 = fam(RS2)
early = ~late


# v6 24.11 p143 (тело к голове p115_next.py, строки 1–41): сети без X2 «рецепт + самообучение» в семействе без X2 состава F1, val в полном стаке.
# На отложенных лентах две такие сети на уровне «группа 0,75 + семейство 0,25» дали +2,2 ± 1,2; в F1 семейство — старые U10 × 0,8.
# Варианты: семейство = (1 − s) · U10 + s · NX (s 0,2 / 0,35 / 0,5) при весе 0,8 и при весах 0,6 / 1,0; столбцы ΔNDCG ×1e-4 к F1: весь | ранняя | поздняя.
# { sed -n '1,41p' p115_next.py; cat p143_body.py; } > p143_nox2.py && NX="<сети без X2>" python p143_nox2.py 0.8 2.5 <K16>
def nds(p, Fm, Fg):
    w = np.array([p[k] for k in KEYS])
    add = p['lam'] * Fm + p['wg'] * Fg
    return ndcg(V, MA @ w + add + rule + eps), ndcg(V, MF @ w + add + rule + eps)


GF1 = 0.1 * f6 + 0.2 * frs2 + 0.7 * fk16
A0, F0 = nds(PB, fu10, GF1)
P(f'-- p143: состав F1 на val: {A0.mean():.5f} | ранняя {A0[early].mean():.5f} | поздняя {F0[late].mean():.5f}')
m3 = lambda d: '{0:+5.1f}±{1:3.1f}'.format(d.mean() * 1e4, d.std(ddof=1) / np.sqrt(len(d)) * 1e4)
NX = [n for n in os.environ.get('NX', '').split() if have(n)]
P('сети без X2:', ' '.join(NX), '| нет:', ' '.join(n for n in os.environ.get('NX', '').split() if not have(n)))
for n in NX + U10[:3]:
    z = fam([n])
    x = ndcg(V, z + eps)
    P(
        f'  одиночная {n:<48} {x.mean():.5f} | {x[late].mean():.5f}; корр. z с U10 {float(np.corrcoef(z, fu10)[0, 1]):.4f}'
    )
fn = fam(NX)
for lam in (0.6, 0.8, 1.0):
    p = dict(PB)
    p['lam'] = lam
    for s in (0.0, 0.2, 0.35, 0.5):
        if lam == 0.8 and s == 0.0:
            continue
        a, f = nds(p, (1 - s) * fu10 + s * fn, GF1)
        P(
            f'  вес семейства {lam}, доля новых сетей {s:.2f}: {m3(a - A0)} | {m3((a - A0)[early])} | {m3((f - F0)[late])}'
        )
P('P143_DONE')
