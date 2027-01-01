import sys, os, re, json, glob
from fractions import Fraction
SRC = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SRC)
import mirror, inputs
HERE = None   # the batch directory, given on the command line
def dumps():
    out = {}; rejected = {}
    for f in sorted(glob.glob(HERE + "/out/*.log")):
        for line in open(f):
            m = re.match(r".*?DUMP Enum\.(\S+) (.*)", line)
            if m: out[m.group(1)] = m.group(2)
    return out
def meta():
    return {l.split()[0]: (l.split()[1] == "1", l.split()[2] in ("1", "2"), l.split()[2] == "2") for l in open(HERE + "/meta.txt")}
def model(dump, setname, grid):
    """Final memory under the model, or ('novalue'|'unsupported', reason)."""
    s = inputs.SETS[setname]; base = inputs.memory(setname)
    base = {k: [Fraction(x) for x in v] if k in "XF" else v for k, v in base.items()}
    final = {k: list(v) for k, v in base.items()}
    for pid in range(grid):
        try: mem = mirror.execute(dump, base, pid, grid, dict(n=s["N"], M=s["M"]))
        except mirror.NoValue as e: return ("novalue", str(e))
        except mirror.Unsupported as e: return ("unsupported", str(e))
        for k in final:
            for j in range(inputs.LEN):
                if mem[k][j] != base[k][j]: final[k][j] = mem[k][j]
    return ("ok", final)
def race(dump, setname, grid):
    """Every program works on the same memory: the final memory of each order
    of the programs. One memory when the order does not matter."""
    import itertools
    s = inputs.SETS[setname]; base = inputs.memory(setname)
    base = {k: [Fraction(x) for x in v] if k in "XF" else v for k, v in base.items()}
    finals = []
    for order in itertools.permutations(range(grid)):
        mem = base
        for pid in order:
            try: mem = mirror.execute(dump, mem, pid, grid, dict(n=s["N"], M=s["M"]))
            except mirror.NoValue as e: return ("novalue", str(e))
            except mirror.Unsupported as e: return ("unsupported", str(e))
        if mem not in finals: finals.append(mem)
    return ("ok", finals[0]) if len(finals) == 1 else ("any", finals)
def plan():
    D = dumps(); M = meta(); runs = []; exp = {}; stats = {}
    for name, (has_store, writes, racing) in M.items():
        if name not in D or "sorryAx" in D[name]: stats["dsl rejects"] = stats.get("dsl rejects", 0) + 1; continue
        if not has_store and not writes: stats["nothing to observe"] = stats.get("nothing to observe", 0) + 1; continue
        grid = 4 if racing else 1 if writes else 4
        for setname in inputs.SETS:
            kind, val = (race if racing else model)(D[name], setname, grid)
            key = "%s %s" % (name, setname)
            if kind == "any":
                exp[key] = {"any": [{k: [str(x) for x in v] for k, v in m.items()} for m in val]}; runs.append([name, setname, grid])
            elif kind == "ok":
                exp[key] = {k: [str(x) for x in v] for k, v in val.items()}; runs.append([name, setname, grid])
            else:
                exp[key] = [kind, val]
                # An entered loop with a zero step would hang the GPU worker.
                if kind == "novalue" and "address" not in val and val != mirror.ZERO_STEP:
                    runs.append([name, setname, grid])
            stats[kind] = stats.get(kind, 0) + 1
            if kind not in ("ok", "any"): stats[kind + ": " + val[:50]] = stats.get(kind + ": " + val[:50], 0) + 1
    json.dump(runs, open(HERE + "/plan.json", "w")); json.dump(exp, open(HERE + "/expected.json", "w"))
    for k in sorted(stats): print("%6d  %s" % (stats[k], k))
    print("launches planned:", len(runs))
def compare():
    exp = json.load(open(HERE + "/expected.json")); rows = {}; detail = []
    for line in open(HERE + "/gpu.jsonl"):
        r = json.loads(line); key = "%s %s" % (r["name"], r["set"]); e = exp.get(key, ["dsl", "rejected by the DSL"]); fam = r["name"].rsplit("_", 1)[0]
        if not r["ok"] and key not in exp: cat = "rejected by Triton and by the DSL"
        elif not r["ok"] and isinstance(e, list): cat = "model has no value (%s), Triton stops" % e[1]
        elif not r["ok"]: cat = "triton error"; detail.append((cat, key, r.get("error", "")))
        elif isinstance(e, list): cat = "model has no value (%s)" % e[1]
        else:
          best = None
          for e in (e["any"] if "any" in e else [e]):
            bad = []; rounded = False
            for k in inputs.BUFS:
                for j in range(inputs.LEN):
                    if k in "XF":
                        if e[k][j] in ("nan", "inf", "-inf"):
                            if r[k][j] != e[k][j]: bad.append("%s[%d] gpu=%s model=%s" % (k, j, r[k][j], e[k][j]))
                            continue
                        g = Fraction(float.fromhex(r[k][j])) if r[k][j] not in ("nan", "inf", "-inf") else None; m = Fraction(e[k][j])
                        if g == m: continue
                        if g is not None and abs(g - m) <= abs(m) * Fraction(1, 10**6): rounded = True; continue
                        bad.append("%s[%d] gpu=%s model=%s" % (k, j, None if g is None else float(g), float(m)))
                    elif int(e[k][j]) != r[k][j]: bad.append("%s[%d] gpu=%d model=%s" % (k, j, r[k][j], e[k][j]))
            if best is None or len(bad) < len(best[0]): best = (bad, rounded)
          if best is not None:
            bad, rounded = best
            cat = "DIFFERENT" if bad else ("same up to float rounding" if rounded else "same")
            if "any" in exp[key] and not bad: cat = "one of the orders the model allows"
            if bad: detail.append((cat, key, "; ".join(bad[:4])))
        rows.setdefault(cat, {}).setdefault(fam, 0); rows[cat][fam] += 1
    for cat in sorted(rows): print("%6d  %s   [%d kernels]" % (sum(rows[cat].values()), cat, len(rows[cat])))
    print()
    fams = {}
    for cat, key, msg in detail:
        if cat == "DIFFERENT": fams.setdefault(key.split()[0].rsplit("_", 1)[0], []).append((key, msg))
    for fam in sorted(fams): print(fam, len(fams[fam])); print("    ", fams[fam][0][0], "|", fams[fam][0][1][:230])
    errs = {}
    for cat, key, msg in detail:
        if cat == "triton error": errs.setdefault(msg[:90], []).append(key)
    print()
    for msg in sorted(errs, key=lambda m: -len(errs[m]))[:15]: print("%5d triton error: %s   e.g. %s" % (len(errs[msg]), msg, errs[msg][0]))
if __name__ == "__main__":
    HERE = os.path.abspath(sys.argv[2]); globals()[sys.argv[1]]()
