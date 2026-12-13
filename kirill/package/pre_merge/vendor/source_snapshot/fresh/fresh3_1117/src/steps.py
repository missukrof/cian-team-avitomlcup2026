import sys, json

for f in sys.argv[1:]:
    r = [json.loads(l) for l in open(f) if l.startswith("{") and '"lam"' in l]
    print(f.split("/")[-1], " ".join("%d:%.5f" % (d["step"], d["lam"]) for d in r))
