"""v6 p22: сверка val и public по всем файлам v6. Для каждого отправленного файла — прирост к K3 на val (весь | поздняя) и на public.
python p22_val_vs_public.py"""

import sys, os

src = open('./tmp/v6_kek/src/p8_stack_add.py').read().split('B0 = score(0.0, 1.75)')[0]
exec(src)
R_ = os.path.expandvars('$SASHA_STORE/avito_cup_v6/runs')
fam = lambda names, suf='val_oof': ldz(','.join(f'{R_}/{n}/{suf}.npy' for n in names.split()))
SSL = 'v6_e4pop_ssl_s71 v6_e4pop_ssl_s72 v6_e4pop_sslw1_s71 v6_e4pop_ssl_pd045_s71 v6_pop_ssl_s71 v6_e4pop_ssl_ep6_s71'
NOS = 'v6_e4pop_s71 v6_e4pop_s72 v6g_abl_pop_s71 v6g_pop_s72 v6g_pop_s73 v6g_pop_pd045_s71'
F6 = 'v6_e4pop_ssl_s71 v6_e4pop_ssl_s72 v6g_abl_pop_s71 v6_e4pop_sslw1_s71 v6_e4pop_ssl_pd045_s71 v6g_pop_pd045_s71'
F14 = SSL + ' ' + NOS + ' v6g_pop_pd045_s72 v6_pop_ssl_pd045_s72'
K3P = 0.3928651
files = [
    ('E4x080k254 (v5)', 0.8 * E4, 0.3932331),
    ('E4POPx080', 0.8 * fam('v6_e4pop_s71'), 0.3942052),
    ('E4POPx120', 1.2 * fam('v6_e4pop_s71'), 0.3949595),
    ('E4x040+E4POPx080', 0.4 * E4 + 0.8 * fam('v6_e4pop_s71'), 0.3945939),
    ('FAM2x160', 1.6 * fam('v6_e4pop_s71 v6_e4pop_s72'), 0.3950132),
    ('FAM6SSLx160', 1.6 * fam(F6), 0.3952373),
    ('SSL6x160', 1.6 * fam(SSL), 0.3955731),
    ('NOSSL6x160', 1.6 * fam(NOS), 0.3955305),
    ('FAM14x200', 2.0 * fam(F14), 0.3953602),
]
B0 = score(0.0, 1.75)
rows = []
print(f'{"файл":<18} {"val весь":>9} {"val поздн.":>10} {"val zs весь":>11} {"public":>7}   сводная (val+public)')
for nm, add, pub in files:
    r = score(add)
    a = (r[0] - B0[0]).mean() * 1e4
    l = ((r[1] - B0[1])[late]).mean() * 1e4
    p = (pub - K3P) * 1e4
    rows.append((nm, a, l, p))
    print(f'{nm:<18} {a:+9.1f} {l:+10.1f} {"":>11} {p:+7.1f}   {(14423 * a + 8578 * p) / 23001:+.1f}', flush=True)
x = np.array([r_[1] for r_ in rows])
y_ = np.array([r_[3] for r_ in rows])
sl = np.polyfit(x, y_, 1)
print(f'public ≈ {sl[0]:.2f} · val {sl[1]:+.1f}; корреляция {np.corrcoef(x, y_)[0, 1]:.2f} (9 файлов, ×1e-4 к K3)')
# то же семейство без дообучения на val
for nm, names, lam in (('SSL6 oof', SSL, 1.6), ('SSL6 zs', SSL, 1.6)):
    r = score(lam * fam(names, 'val_oof' if 'oof' in nm else 'val_zs'))
    print(f'{nm}: к K3 {(r[0] - B0[0]).mean() * 1e4:+.1f} | {((r[1] - B0[1])[late]).mean() * 1e4:+.1f}')
