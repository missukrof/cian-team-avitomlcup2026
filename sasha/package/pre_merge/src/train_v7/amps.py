import ast, os, sys

out = {}
for t in sys.argv[1:]:
    p = os.path.expanduser(f'./cup7/out/nn_{t}/log.txt')
    if not os.path.exists(p):
        out.setdefault('missing', []).append(t)
        continue
    a = ast.literal_eval(open(p).readline().split('args ', 1)[1].strip())
    out.setdefault(a.get('amp', '?'), []).append(t)
for k, v in out.items():
    print(k, len(v), ' '.join(v))
