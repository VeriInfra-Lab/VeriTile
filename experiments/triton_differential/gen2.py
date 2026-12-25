# Second batch: one kernel per feature, with the store of its result.
# (id, kind, python body lines, lean body lines or None when identical)
import os, sys
S=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,S)
W=os.environ.get('WORK', S+'/work')+'/batch2'
import gen
I="tl.store(O + pid * 4 + o, r.to(tl.int64))"; Fl="tl.store(F + pid * 4 + o, r)"
C=[]
SRCPRE = """def sig : CallSignature where
  pointers := [("I", .i32), ("O", .i64)]
  readPorts := ["I"]
  writePorts := ["O"]
def {name} (I O : RegionName) : ComputeKernel :=
  with_triton_call sig call_args [] in triton {{
"""
def c(id, kind, *lines, lean=None, writes=False, race=False, source=False, store=False):
    C.append((id, kind, list(lines), lean, writes, race, source, store))
for op in ["max","min","and","or","xor"]:
    c("at_%s_i"%op,"i","r = tl.atomic_%s(I + o, i * 2 + 1)"%op,writes=True)
    c("at_%s_c"%op,"i","r = tl.atomic_%s(I + o, 12)"%op,writes=True)
    c("at_%s_neg"%op,"i","r = tl.atomic_%s(I + o, -6)"%op,writes=True)
    c("at_%s_l"%op,"i","r = tl.atomic_%s(L + o, l + 3)"%op,writes=True)
    c("at_%s_u"%op,"i","r = tl.atomic_%s(U + o, u + 9)"%op,writes=True)
    c("at_%s_stmt"%op,None,"tl.atomic_%s(I + o, 5, mask=o < 2)"%op,writes=True)
c("at_xchg","i","r = tl.atomic_xchg(I + o, 9)",writes=True)
c("at_xchg_l","i","r = tl.atomic_xchg(L + o, l * 2)",writes=True)
c("at_cas","i","r = tl.atomic_cas(I + o, 3, 77)",writes=True)
c("at_cas_t","i","r = tl.atomic_cas(I + o, i, i + 1)",writes=True)
c("at_add_ret","i","r = tl.atomic_add(I + o, i)",writes=True)
c("at_add_wrap","i","r = tl.atomic_add(I + o, 2147483647)",writes=True)
c("at_add_u","i","r = tl.atomic_add(U + o, u)",writes=True)
c("at_add_expr","i","r = tl.atomic_add(I + o, 1) + 10",writes=True)
c("at_add_l","i","r = tl.atomic_add(L + o, l)",writes=True)
c("at_add_mask",None,"tl.atomic_add(I + o, 5, mask=o < 2)",writes=True)
c("at_addr","i","r = tl.atomic_max(I + (3 - o), i)",writes=True)
# pointer variables: a pointer below its tensor is a value; only an access checks it
c("pv_back","i","p = I - 1","r = tl.load(p + 1 + o)")
c("pv_back2","i","p = I - 2","q = p + 2","r = tl.load(q + o)")
c("pv_mask","i","p = I - 2","r = tl.load(p + o, mask=o >= 2, other=0)")
c("pv_host","i","p = I + (pid - 1)","r = tl.load(p + 1 + o)")
c("pv_sub","i","p = I + 3","r = tl.load(p - o)")
c("pv_inc","i","p = I - 1","p += 1","r = tl.load(p + o)")
c("pv_dec","i","p = I + 2","p -= 2","r = tl.load(p + o)")
c("pv_below","i","p = I - 1","r = tl.load(p + o)")
# block pointers: base, strides and offsets are signed; only an access checks them
BP=lambda base, off: "bp = tl.make_block_ptr(base=%s, shape=(8,), strides=(1,), offsets=(%s,), block_shape=(4,), order=(0,))"%(base,off)
c("bp_plain","i",BP("I","1"),"r = tl.load(bp)")
c("bp_adv","i",BP("I","0"),"bp = tl.advance(bp, (2,))","r = tl.load(bp)")
c("bp_back","i",BP("I","1"),"bp = tl.advance(bp, (-2,))","bp = tl.advance(bp, (1,))","r = tl.load(bp)")
c("bp_back_dyn","i",BP("I","1"),"bp = tl.advance(bp, (pid - 3,))","bp = tl.advance(bp, (3 - pid,))","r = tl.load(bp)")
c("bp_low_pad","i",BP("I","2"),"bp = tl.advance(bp, (-4,))","r = tl.load(bp, boundary_check=(0,), padding_option=\"zero\")")
c("bp_high_pad","i",BP("I","6"),"r = tl.load(bp, boundary_check=(0,), padding_option=\"zero\")")
c("bp_neg_off","i",BP("I","pid - 2"),"r = tl.load(bp, boundary_check=(0,), padding_option=\"zero\")")
c("bp_neg_base","i",BP("I - 1","1"),"r = tl.load(bp)")
c("bp_neg_base2","i",BP("I - 3","2"),"bp = tl.advance(bp, (1,))","r = tl.load(bp)")
c("bp_host_base","i",BP("I + (pid - 2)","2"),"r = tl.load(bp)")
c("bp_neg_stride","i","bp = tl.make_block_ptr(base=I + 3, shape=(4,), strides=(-1,), offsets=(0,), block_shape=(4,), order=(0,))","r = tl.load(bp)")
c("bp_below","i",BP("I","-1"),"r = tl.load(bp)")
c("bp_below_adv","i",BP("I","0"),"bp = tl.advance(bp, (-1,))","r = tl.load(bp)")
c("bp_st_low",None,BP("I","-2"),"tl.store(bp, i + 50, boundary_check=(0,))",writes=True)
c("bp_st_adv",None,BP("I","1"),"bp = tl.advance(bp, (-3,))","tl.store(bp, i + 60, boundary_check=(0,))",writes=True)
c("bp_st_back",None,BP("I","1"),"bp = tl.advance(bp, (-2,))","bp = tl.advance(bp, (1,))","tl.store(bp, i + 70)",writes=True)
c("tuple_pair","i","t = i, l","r = t[0] + t[1]")
c("tuple_unpack","i","t = i, l","a, c = t","r = c - a")
c("tuple_last","i","t = i, l, h","r = t[-1] * 2")
c("tuple_max","i","t = tl.max(xf, 0, return_indices=True)","r = t[1] + 1")
c("tuple_max_v","f","t = tl.max(xf, 0, return_indices=True)","r = t[0]")
c("tuple_swz","i","t = tl.swizzle2d(pid, pid + 1, 4, 4, 2)","r = t[0] * 10 + t[1]")
c("down","i","acc = pid","for q in range(5, 0, -1):\n        acc = acc * 2 + q","r = acc",
  lean=["acc = pid","for q in range(5, 0, -1) {\n    acc = acc * 2 + q\n  }","r = acc"])
c("down2","i","acc = pid","for q in range(7, 1, -2):\n        acc = acc * 3 + q","r = acc",
  lean=["acc = pid","for q in range(7, 1, -2) {\n    acc = acc * 3 + q\n  }","r = acc"])
c("up_step","i","acc = pid","for q in range(1, 8, 3):\n        acc = acc * 3 + q","r = acc",
  lean=["acc = pid","for q in range(1, 8, 3) {\n    acc = acc * 3 + q\n  }","r = acc"])
c("loop_n","i","acc = l","for q in range(N):\n        acc = acc + q * 2","r = acc",
  lean=["acc = l","for q in range(N) {\n    acc = acc + q * 2\n  }","r = acc"])
for id,e in [("shl_ll","l << 3"),("shl_li","l << i"),("shr_l","l >> 2"),("shr_i","i >> 1"),("shr_ii","i >> i"),
    ("shr_u","u >> 3"),("shl_u","u << 4"),("shl_b","b << 3"),("fdiv_neg","(-i) // 2"),("fdiv_i3","i // 3"),
    ("fdiv_in3","i // -3"),("mod_i3","i % 3"),("mod_in3","i % -3"),("mod_ln7","l % -7"),("fdiv_ln7","l // -7"),
    ("fdiv_il","i // l"),("mod_il","i % l"),("fdiv_ub","u // b"),("mod_ub","u % b"),
    ("mul_wrap","(i * 65536) * 65536"),("mul_u","u * u"),("mul_b","b * 3"),("mul_h","h * h"),("mul_l","l * l"),
    ("add_h","h + h"),("add_b","b + b"),("sub_b","b - 201"),("sub_u","u - 8"),("neg_b","-b"),("neg_u","-u"),("neg_i","-i"),
    ("neg_h","-h"),("inv_u","~u"),("inv_i","~i"),("inv_b","~b"),("inv_l","~l"),
    ("to_u8","i.to(tl.uint8)"),("to_i8","i.to(tl.int8)"),("to_i16","l.to(tl.int16)"),("to_i32","u.to(tl.int32)"),
    ("to_u32","i.to(tl.uint32)"),("to_u64","i.to(tl.uint64)"),("to_i64","u.to(tl.int64)"),("to_u16","h.to(tl.uint16)"),
    ("f_to_i32","xf.to(tl.int32)"),("f_to_i64","xf.to(tl.int64)"),("f_to_u8","xf.to(tl.uint8)"),
    ("abs_i","tl.abs(i)"),("abs_l","tl.abs(l)"),("abs_h","tl.abs(h)"),
    ("min_il","tl.minimum(i, l)"),("max_ub","tl.maximum(u, b)"),("max_iu","tl.maximum(i, u)"),("min_hb","tl.minimum(h, b)"),
    ("where_ub","tl.where(i > 0, u, b)"),("where_il","tl.where(i > 0, i, l)"),("where_hb","tl.where(i > 0, h, b)"),
    ("where_big","tl.where(i > 0, 3000000000, 1)"),("where_neg","tl.where(i > 0, -3000000000, 1)"),
    ("cmp","(i < l) & (u > b)"),("cmp_iu","i < u"),("cmp_hb","h < b"),("cmp_lu","l > u"),("cmp_eq","i == b"),
    ("xor_il","i ^ l"),("or_bh","b | h"),("and_ui","u & i"),("and_ineg","i & -8"),("or_ineg","i | -8"),("xor_hneg","h ^ -1"),
    ("add_iu","i + u"),("add_ib","i + b"),("add_hb","h + b"),("add_lu","l + u"),("sub_iu","i - u"),("mul_iu","i * u"),
    ("add_hi","h + i"),("mul_hb","h * b"),
    ("cumsum_h","tl.cumsum(h, 0)"),("cumsum_b","tl.cumsum(b, 0)"),("cumprod_h","tl.cumprod(h, 0)"),
    ("sum_h","tl.sum(h, axis=0)"),("sum_i","tl.sum(i, axis=0)"),("sum_u","tl.sum(u, axis=0)"),("sum_l","tl.sum(l, axis=0)"),
    ("max_u","tl.max(u, axis=0)"),("min_u","tl.min(u, axis=0)"),("max_h","tl.max(h, axis=0)"),("min_l","tl.min(l, axis=0)"),
    ("argmax_i","tl.argmax(i, axis=0)"),("argmin_x","tl.argmin(xf, axis=0)"),("xorsum_u","tl.xor_sum(u, axis=0)"),
    ("cdiv_b","tl.cdiv(b, 7)"),("cdiv_u","tl.cdiv(u, 3)"),("cdiv_i","tl.cdiv(i, 3)"),("cdiv_bb","tl.cdiv(b, b)"),
    ("cdiv_l","tl.cdiv(l, 5)"),("cdiv_pid","tl.cdiv(pid + 5, 2)"),
    ("ld_pid","tl.load(I + pid + 1)"),("ld_mod","tl.load(I + (o + 1) % 4)"),("ld_rev","tl.load(L + (3 - o))"),
    ("ld_neg","tl.load(I + (o - 1), mask=o > 0, other=-5)"),("ld_ioff","tl.load(L + i, mask=(i >= 0) & (i < 4), other=7)"),
    ("ld_sub","tl.load(I + 5 - o - 2)"),("ld_psub","tl.load((I + 4) - (o + 1))"),
    ("umulhi","tl.umulhi(u, u)"),("pidmix","(pid * 1000003) ^ (pid << 20)"),("nprog","tl.num_programs(0) * pid - 1"),
    ("argN","N * N - i"),("argM","M * 4000000000 + l"),("argNM","N + M"),("argN_sh","i << (N & 3)"),
    ("bool_sum","tl.sum((i > 0).to(tl.int32), axis=0)"),("bool_to","(i > 0).to(tl.int8) - 2"),
    ("sort_i","tl.sort(i)"),("sort_u","tl.sort(u)"),("flip_i","tl.flip(i, 0)")]:
    c(id,"i","r = "+e)
for id,e in [("tdiv_i","i / 2"),("tdiv_ii","i / (i * i + 1)"),("f_mul","xf * 3"),("f_addi","xf + i"),("f_addb","xf + b"),
    ("f_neg","-xf"),("f_abs","tl.abs(xf)"),("f_max","tl.maximum(xf, 0.25)"),("f_min","tl.minimum(xf, i)"),
    ("f_where","tl.where(xf > 0, xf, i)"),("f_sum","tl.sum(xf, axis=0)"),("f_cum","tl.cumsum(xf, 0)"),
    ("i_to_f","i.to(tl.float32)"),("l_to_f","l.to(tl.float32)"),("u_to_f","u.to(tl.float32)"),("f_sub","xf - 0.5"),
    ("f_div","xf / 4"),("f_fdiv","xf // 1"),("f_mod","xf % 2"),("f_max0","tl.max(xf, axis=0)"),("f_sq","xf * xf")]:
    c(id,"f","r = "+e)
# counted `while` loops, written as Python source (`with_triton_call`)
OUT="tl.store(O + pid * 4, (acc * 1000 + a).to(tl.int64))"
c("w_up",None,"pid = tl.program_id(0)","a = pid","acc = pid * 0","while a < 7:\n        acc = acc * 3 + a\n        a += 2",OUT,source=True,store=True)
c("w_le",None,"pid = tl.program_id(0)","a = pid","acc = pid * 0","while a <= 6:\n        acc = acc + a\n        a = a + 3",OUT,source=True,store=True)
c("w_down",None,"pid = tl.program_id(0)","a = pid + 9","acc = pid * 0","while a > 2:\n        acc = acc * 2 + a\n        a -= 2",OUT,source=True,store=True)
c("w_ge0",None,"pid = tl.program_id(0)","a = pid + 3","acc = pid * 0","while a >= 0:\n        acc = acc + a\n        a = a - 2",OUT,source=True,store=True)
c("w_left",None,"pid = tl.program_id(0)","a = pid","acc = pid * 0","while 5 > a:\n        acc = acc + a * a\n        a += 1",OUT,source=True,store=True)
c("w_none",None,"pid = tl.program_id(0)","a = pid + 8","acc = pid + 1","while a < 7:\n        acc = acc * 3\n        a += 1",OUT,source=True,store=True)
c("w_load",None,"pid = tl.program_id(0)","a = tl.load(I + 3)","acc = pid * 0","while a > 0:\n        acc = acc + a\n        a -= 3",OUT,source=True,store=True)
c("w_store",None,"pid = tl.program_id(0)","a = pid * 4","acc = pid * 0","while a < pid * 4 + 4:\n        tl.store(O + a, (a * a).to(tl.int64))\n        a += 1",source=True,store=True)
# every program of the grid works on the same cells
c("ra_add",None,"tl.atomic_add(I + o, pid + 1)",race=True)
c("ra_add_same",None,"tl.atomic_add(I + o * 0, o + pid)",race=True)
c("ra_add_l",None,"tl.atomic_add(L + o * 0, (o + pid).to(tl.int64))",race=True)
c("ra_add_f",None,"tl.atomic_add(X + 1, pid + 0.5)",race=True)
c("ra_max",None,"tl.atomic_max(I + o, pid * 50 - 60)",race=True)
c("ra_min",None,"tl.atomic_min(I + o, pid * 50 - 60)",race=True)
c("ra_and",None,"tl.atomic_and(I + 3, 255 - pid)",race=True)
c("ra_or",None,"tl.atomic_or(I + 2, pid + 8)",race=True)
c("ra_xor",None,"tl.atomic_xor(I + o, pid + 1)",race=True)
c("ra_xchg",None,"r = tl.atomic_xchg(I + 0, pid + 10)","tl.store(O + pid, r.to(tl.int64))",race=True)
c("ra_cas",None,"r = tl.atomic_cas(I + 2, 0, pid + 1)","tl.store(O + pid, r.to(tl.int64))",race=True)
c("ra_cas_t",None,"z = tl.load(I + 1) * 0","r = tl.atomic_cas(I + 2, z, z + pid + 1)","tl.store(O + pid, r.to(tl.int64))",race=True)
c("ra_add_ret",None,"r = tl.atomic_add(I + 0, 1)","tl.store(O + pid, r.to(tl.int64))",race=True)
c("st_rev",None,"tl.store(I + (3 - o), i)",writes=True)
c("st_cast",None,"tl.store(B + o, i)",writes=True)
c("st_cast_h",None,"tl.store(H + o, l)",writes=True)
c("st_cast_u",None,"tl.store(U + o, i)",writes=True)
c("st_cast_f",None,"tl.store(X + o, i)",writes=True)
c("st_cast_if",None,"tl.store(I + o, xf)",writes=True)
c("st_mask",None,"tl.store(I + o, i * 2, mask=i > 0)",writes=True)
c("st_scalar",None,"tl.store(L + 2, pid + 40)",writes=True)
def build():
    py=["import triton, triton.language as tl\n"]; meta=[]; lean=["import VeriTile.Triton\nopen VeriTile.Triton\n",gen.PRE,"namespace Enum\n"]; files=[]
    for k,(id,kind,lines,le,writes,race,source,store) in enumerate(C):
        sfx={"i":I,"f":Fl,None:None}[kind]; name="X_"+id
        le=le or lines
        py.append(gen.PYPRE.format(name=name)+"".join("    %s\n"%x for x in lines)+("    "+sfx+"\n" if sfx else ""))
        if source:
            # the Python text itself, read by the source front end
            body=SRCPRE.format(name=name)+"".join("    %s\n"%x for x in lines)+"  }\n"
            head="import VeriTile.Triton\nimport VeriTile.Triton.DSL.CallSignature\nimport VeriTile.Triton.Source\nopen VeriTile.Triton\n"
            open(W+'/lean/%s.lean'%name,'w').write(head+gen.PRE+"namespace Enum\n"+body+"end Enum\n#dump Enum.%s\n"%name)
        else:
            body=gen.LEANPRE.format(name=name)+gen.NREF("".join("  %s\n"%x for x in le))+("  "+sfx+"\n" if sfx else "")+"}\n"
            open(W+'/lean/%s.lean'%name,'w').write("".join(lean)+body+"end Enum\n#dump Enum.%s\n"%name)
        meta.append("%s %d %d"%(name,1 if (sfx or store) else 0,2 if race else 1 if writes else 0))
    open(W+'/kern.py','w').write("".join(py)); open(W+'/meta.txt','w').write("\n".join(meta)+"\n"); print(len(C),"kernels")
if __name__=="__main__":
    for d in ("lean","out"): os.makedirs(W+"/"+d, exist_ok=True)
    build()
