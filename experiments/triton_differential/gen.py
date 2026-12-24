# Generates the differential-test kernels: the comparison harness's kernels,
# each followed by a store of its result, as Triton source and as DSL source.
import sys, re, os
S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, S)
W=os.environ.get('WORK', S+'/work')
import cases
PRE=open(S+'/dump_prelude.lean').read()
PYPRE = """@triton.jit
def {name}(X, I, L, U, B, H, O, F, N: tl.int32, M: tl.int64):
    o = tl.arange(0, 4)
    pid = tl.program_id(0)
    xf = tl.load(X + o)
    i = tl.load(I + o)
    l = tl.load(L + o)
    u = tl.load(U + o)
    b = tl.load(B + o)
    h = tl.load(H + o)
"""
LEANPRE = """def {name} (X I L U B H O F : RegionName) (n : Int) : ComputeKernel := triton {{
  tl.region X = tl.float32, I = tl.int32, L = tl.int64, U = tl.uint32, B = tl.uint8, H = tl.int16, O = tl.int64, F = tl.float32
  tl.param M : tl.int64
  o = tl.arange(0, 4)
  pid = tl.program_id(0)
  xf = tl.load(X + o)
  i = tl.load(I + o)
  l = tl.load(L + o)
  u = tl.load(U + o)
  b = tl.load(B + o)
  h = tl.load(H + o)
"""
def rtype(id, j):
    """dtype and shape of the result register, from the first-pass print."""
    try: t=open(W+'/first/%s.out'%id).read()
    except OSError: return None
    m=re.search(r'def Enum\.%s_%d :.*?(?=\ndef Enum\.|\Z)'%(re.escape(id),j), t, re.S)
    if not m: return None
    body=m.group(0)
    for var in ('r','a'):
        hits=re.findall(r'ComputeStmt\.assign TileDType\.(\w+) \[([0-9, ]*)\]\s+"%s"'%var, body)
        if hits:
            d,sh=hits[-1]; return var,d,[int(x) for x in sh.split(',') if x.strip()]
    return None
def suffix(rt):
    if rt is None: return None
    var,d,sh=rt
    if sh not in ([],[4]): return None
    if d in ('nat','int','bool'): return "tl.store(O + pid * 4 + o, %s.to(tl.int64))"%var
    if d in ('real','fp32'): return "tl.store(F + pid * 4 + o, %s)"%var
    return None
NREF=lambda t: re.sub(r'\bN\b','$((VeriTile.Triton.DSL.CallValue.integer32 n : Int))',t)
WRITES=('tl.store','atomic')
def build():
    py=["import triton, triton.language as tl\n"]; meta=[]
    for case in cases.K:
        id,setup,stmt=case
        lean=["import VeriTile.Triton\nopen VeriTile.Triton\n",PRE,"namespace Enum\n"]
        names=[]
        for j,c in enumerate(cases.LAD):
            sfx=suffix(rtype(id,j))
            ps=stmt[0] if isinstance(stmt,tuple) else stmt
            ls=stmt[1] if isinstance(stmt,tuple) else stmt
            if isinstance(stmt,tuple) and sfx: sfx=None   # loops / ifs: result not visible after the block
            name="%s_%d"%(id,j)
            body_py="".join("    %s\n"%x for x in setup)+"    "+ps.replace("{C}",cases.lit(c))+"\n"+("    "+sfx+"\n" if sfx else "")
            body_le=NREF("".join("  %s\n"%x for x in setup)+"  "+ls.replace("{C}",cases.lit(c)))+"\n"+("  "+sfx+"\n" if sfx else "")+"}\n"
            py.append(PYPRE.format(name=name)+body_py)
            lean.append(LEANPRE.format(name=name)+body_le)
            writes=any(w in (ps+" ".join(setup)) for w in WRITES)
            meta.append("%s %d %d"%(name,1 if sfx else 0,1 if writes else 0)); names.append(name)
        lean.append("end Enum\n"+"".join("#dump Enum.%s\n"%n for n in names))
        open(W+'/batch1/lean/%s.lean'%id,'w').write("".join(lean))
    open(W+'/batch1/kern.py','w').write("".join(py)); open(W+'/batch1/meta.txt','w').write("\n".join(meta)+"\n")
def first():
    """The kernels without a result store, printed with `#print`: the type and
    shape of each result decide which store follows it."""
    for case in cases.K:
        id=case[0]; names=[]; out=["import VeriTile.Triton\nopen VeriTile.Triton\nnamespace Enum\n"]
        for j,c in enumerate(cases.LAD):
            name="%s_%d"%(id,j); ls=case[2][1] if isinstance(case[2],tuple) else case[2]
            out.append(LEANPRE.format(name=name)+NREF("".join("  %s\n"%x for x in case[1])+"  "+ls.replace("{C}",cases.lit(c)))+"\n}\n"); names.append(name)
        out.append("end Enum\nset_option pp.deepTerms true\nset_option pp.maxSteps 1000000\nset_option pp.proofs false\nopen Enum\n"+"".join("#print %s\n"%n for n in names))
        open(W+'/first/%s.lean'%id,'w').write("".join(out))
if __name__=="__main__":
    for d in ('first','batch1/lean','batch1/out'): os.makedirs(W+'/'+d, exist_ok=True)
    first() if sys.argv[1:]==['first'] else build()
