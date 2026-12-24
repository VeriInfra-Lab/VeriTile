# Runs the planned (kernel, input set, grid) launches on the GPU and records every buffer afterwards.
import os, sys, json, traceback
os.environ.setdefault("TRITON_PRINT_AUTOTUNING", "0")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
if len(sys.argv) > 1: sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[1])))   # kern.py is beside the plan
import inputs
DT = dict(X="float32", I="int32", L="int64", U="uint32", B="uint8", H="int16", O="int64", F="float32")
def work(chunk):
    import torch, kern
    out = []
    for name, setname, grid in chunk:
        rec = dict(name=name, set=setname, grid=grid)
        try:
            mem = inputs.memory(setname); s = inputs.SETS[setname]
            ts = {k: torch.tensor(mem[k], dtype=getattr(torch, DT[k]), device="cuda") for k in inputs.BUFS}
            getattr(kern, name)[(grid,)](*[ts[k] for k in inputs.BUFS], s["N"], s["M"])
            torch.cuda.synchronize()
            for k in inputs.BUFS:
                v = ts[k].cpu()
                rec[k] = [float(x).hex() for x in v.tolist()] if k in "XF" else [int(x) for x in v.tolist()]
            rec["ok"] = True
        except Exception as e:
            rec["ok"] = False; rec["error"] = (str(e).strip().split("\n")[-1])[:200]; rec["kind"] = type(e).__name__
        out.append(rec)
    return out
if __name__ == "__main__":
    import multiprocessing as mp
    plan = json.load(open(sys.argv[1])); nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    by = {}
    for p in plan: by.setdefault(p[0].rsplit("_", 1)[0], []).append(p)
    chunks = list(by.values())
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, maxtasksperchild=4) as pool, open(sys.argv[2], "w") as f:
        done = 0
        for res in pool.imap_unordered(work, chunks):
            for r in res: f.write(json.dumps(r) + "\n")
            f.flush(); done += 1
            print("chunk", done, "of", len(chunks), flush=True)
