import json, glob, sys, os

rows = []
for f in sorted(glob.glob("work/fresh_1113/logs/" + sys.argv[1] + "*.log")):
    c = []
    s = []
    t = 0
    done = False
    for l in open(f):
        if l.startswith("{"):
            try:
                d = json.loads(l)
                c.append(d.get("c", 0))
                s.append(d.get("s0.25", 0))
                t = d.get("t", 0)
            except Exception:
                pass
        if "done best" in l:
            done = True
    if c:
        rows.append((os.path.basename(f)[:-4], max(c), max(s), c[-1], s[-1], t, done))
for r in sorted(rows, key=lambda r: -r[4]):
    print(
        f"{r[0]:14s} last c {r[3]:.4f} s {r[4]:.4f} | best c {r[1]:.4f} s {r[2]:.4f} | t={r[5]} {'done' if r[6] else 'running'}"
    )
