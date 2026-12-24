# (id, setup lines, statement with {C}); setup/stmt may be a (python, lean) pair.
LAD = [127,128,255,256,32767,32768,2**31-1,2**31,2**32-1,2**32,2**63-1,2**63,2**64-1,2**64,
       -1,-128,-129,-32768,-32769,-2**31,-2**31-1,-2**63,-2**63-1]
K = []
def kind(id, T, setup=()): K.append(("K_"+id, setup, "r = %s + {C}" % T if isinstance(T,str) else tuple("r = %s + {C}" % t for t in T)))
def op(id, stmt, setup=()): K.append(("O_"+id, setup, stmt))
# ---- where the integer tensor comes from
for n,t in [("pid","pid"),("nprog","tl.num_programs(0)"),("arange_var","o"),("arange","tl.arange(0, 4)"),
            ("i32","i"),("i64","l"),("u32","u"),("u8","b"),("i16","h"),("argN","N"),("argM","M"),
            ("load_i32","tl.load(I + o)"),("load_i64","tl.load(L + o)"),("load_u8","tl.load(B + o)"),
            ("to_i64","pid.to(tl.int64)"),("cast_i64","tl.cast(pid, tl.int64)"),("to_i8","pid.to(tl.int8)"),
            ("to_u32","pid.to(tl.uint32)"),("to_i16","i.to(tl.int16)"),("f_to_i32","xf.to(tl.int32)"),
            ("f_cast_i64","tl.cast(xf, tl.int64)"),("l_to_i32","l.to(tl.int32)"),("to_u8","i.to(tl.uint8)"),
            ("add","(pid + pid)"),("mul2","(pid * 2)"),("neg","(-pid)"),("inv","(~pid)"),("fdiv2","(pid // 2)"),
            ("mod2","(pid % 2)"),("and3","(pid & 3)"),("shl","(pid << 1)"),("shr","(pid >> 1)"),
            ("i32_i64","(pid + l)"),("ti32_i64","(i + l)"),("u8_u8","(b + b)"),("u8_i32","(b + i)"),
            ("u32_i32","(u + i)"),("i16_2","(h * 2)"),("i16_i16","(h + h)"),("neg_i64","(-l)"),("neg_u8","(-b)"),
            ("sum_i32","tl.sum(i, axis=0)"),("max_i32","tl.max(i, axis=0)"),("min_i32","tl.min(i, axis=0)"),
            ("argmax","tl.argmax(xf, axis=0)"),("argmin","tl.argmin(xf, axis=0)"),("sum_u8","tl.sum(b, axis=0)"),
            ("sum_i64","tl.sum(l, axis=0)"),("sum_i16","tl.sum(h, axis=0)"),("max_u8","tl.max(b, axis=0)"),
            ("xor_sum","tl.xor_sum(i, axis=0)"),
            ("where_ii","tl.where(xf > 0, i, i)"),("where_i0","tl.where(xf > 0, i, 0)"),
            ("where_big","tl.where(xf > 0, 3000000000, 0)"),("where_li","tl.where(xf > 0, l, i)"),
            ("where_b0","tl.where(xf > 0, b, 0)"),
            ("full_i32","tl.full([4], 3, tl.int32)"),("full_i64","tl.full([4], 3, tl.int64)"),
            ("zeros_i64","tl.zeros([4], tl.int64)"),("zeros_kw","tl.zeros([4], dtype=tl.int32)"),
            ("zeros_like","tl.zeros_like(i)"),("full_i8","tl.full([], 3, tl.int8)"),("full_like","tl.full_like(l, 3)"),
            ("minimum","tl.minimum(i, i)"),("maximum3","tl.maximum(i, 3)"),("maximum_l","tl.maximum(l, 3)"),
            ("maximum_big","tl.maximum(i, 3000000000)"),
            ("clamp","tl.clamp(i, 0, 5)"),("abs","tl.abs(i)"),("abs_l","tl.abs(l)"),("clamp_b","tl.clamp(b, 0, 5)"),
            ("cumsum","tl.cumsum(i, 0)"),("cumsum_u8","tl.cumsum(b, 0)"),("cumprod","tl.cumprod(i, 0)"),
            ("cumprod_u8","tl.cumprod(b, 0)"),("sort","tl.sort(i)"),("flip","tl.flip(i)"),
            ("broadcast","tl.broadcast_to(l, [4])"),("expand","tl.expand_dims(l, 0)"),("reshape","tl.reshape(l, [2, 2])"),
            ("idx_col","l[:, None]"),("idx_row","b[None, :]"),("cat","tl.cat(b, b)"),("gather","tl.gather(l, o, 0)"),
            ("randint","tl.randint(7, o)"),("umulhi","tl.umulhi(u, u)"),
            ("atomic_add","tl.atomic_add(I + o, i)"),("atomic_xchg","tl.atomic_xchg(I + o, i)"),
            ("atomic_cas","tl.atomic_cas(I + o, i, i)"),("atomic_add_l","tl.atomic_add(L + o, l)"),
            ("atomic_max_b","tl.atomic_max(B + o, b)"),
            ("cdiv","tl.cdiv(pid, 2)"),("cdiv_l","tl.cdiv(l, 2)"),("swizzle","tl.swizzle2d(pid, pid, 4, 4, 2)"),
            ("bool","(pid < 3)"),("bool_and","((pid < 3) & (pid > 1))")]:
    kind(n,t)
kind("var","a",("a = pid",)); kind("var_l","a",("a = l + 1",)); kind("var_b","a",("a = b",))
kind("var_cast","a",("a = pid.to(tl.int64)",)); kind("var_sum","a",("a = tl.sum(l, axis=0)",))
kind("var_where","a",("a = tl.where(xf > 0, b, 0)",)); kind("var2","c",("a = l","c = a"))
kind("tuple","c",("a, c = pid, l",))
kind("aug","a",("a = pid","a += 1")); kind("aug_l","a",("a = l","a += 1"))
for n,rng in [("range4","range(4)"),("rangeN","range(N)"),("rangeM","range(M)"),("range0N2","range(0, N, 2)"),
              ("tlrange","tl.range(4)"),("static","tl.static_range(4)"),("range_pid","range(pid)"),
              ("range_l","range(tl.sum(l, axis=0))")]:
    K.append(("K_loop_"+n, (), ("for q in %s:\n        r = q + {C}" % rng, "for q in %s {\n    r = q + {C}\n  }" % rng)))
K.append(("K_if", (), ("a = pid\n    if N > 0:\n        a = pid + 1\n    r = a + {C}", "a = pid\n  if N > 0 {\n    a = pid + 1\n  }\n  r = a + {C}")))
K.append(("K_while", (), ("a = pid\n    while a < 3:\n        a = a + 1\n    r = a + {C}", "a = pid\n  while a < 3 {\n    a = a + 1\n  }\n  r = a + {C}")))
K.append(("K_while_l", (), ("a = tl.sum(l, axis=0)\n    while a < 3:\n        a = a + 1\n    r = a + {C}", "a = tl.sum(l, axis=0)\n  while a < 3 {\n    a = a + 1\n  }\n  r = a + {C}")))
# ---- which operation
for n,o_ in [("add","+"),("sub","-"),("mul","*"),("truediv","/"),("floordiv","//"),("mod","%"),("and","&"),
             ("or","|"),("xor","^"),("shl","<<"),("shr",">>"),("lt","<"),("le","<="),("gt",">"),("ge",">="),
             ("eq","=="),("ne","!=")]:
    op(n+"_r","r = pid %s {C}" % o_); op(n+"_l","r = {C} %s pid" % o_)
    op(n+"_u8","r = b %s {C}" % o_); op(n+"_i64","r = l %s {C}" % o_)
    if n not in ("lt","le","gt","ge","eq","ne"): op("aug_"+n,"a %s= {C}" % o_,("a = pid",)); op("aug_"+n+"_u8","a %s= {C}" % o_,("a = b",))
for n,s in [("where_r","r = tl.where(xf > 0, i, {C})"),("where_l","r = tl.where(xf > 0, {C}, i)"),
            ("where_u8","r = tl.where(xf > 0, b, {C})"),("where_both","r = tl.where(xf > 0, {C}, 0)"),
            ("cdiv_r","r = tl.cdiv(pid, {C})"),("cdiv_l","r = tl.cdiv({C}, pid)"),("cdiv_u8","r = tl.cdiv(b, {C})"),
            ("clamp_hi","r = tl.clamp(i, 0, {C})"),("clamp_lo","r = tl.clamp(i, {C}, 5)"),("clamp_u8","r = tl.clamp(b, 0, {C})"),
            ("minimum","r = tl.minimum(i, {C})"),("maximum","r = tl.maximum(i, {C})"),("maximum_l","r = tl.maximum({C}, i)"),
            ("minimum_u8","r = tl.minimum(b, {C})"),
            ("fn_add","r = tl.add(pid, {C})"),("fn_sub","r = tl.sub(pid, {C})"),("fn_mul","r = tl.mul(pid, {C})"),
            ("fn_fdiv","r = tl.fdiv(pid, {C})"),("fn_add_noov","r = tl.add(pid, {C}, sanitize_overflow=False)"),
            ("store","tl.store(I + o, {C})"),("store_u8","tl.store(B + o, {C})"),("store_scalar","tl.store(I, {C})"),
            ("full","r = tl.full([4], {C}, tl.int32)"),("full_u8","r = tl.full([4], {C}, tl.uint8)"),
            ("load_other","r = tl.load(I + o, mask=o < 2, other={C})"),("load_other_u8","r = tl.load(B + o, mask=o < 2, other={C})"),
            ("atomic_add","r = tl.atomic_add(I + o, {C})"),("atomic_add_u8","r = tl.atomic_add(B + o, {C})"),
            ("atomic_xchg","r = tl.atomic_xchg(I + o, {C})"),("atomic_cas","r = tl.atomic_cas(I + o, {C}, i)"),
            ("atomic_cas_v","r = tl.atomic_cas(I + o, i, {C})"),("atomic_max","r = tl.atomic_max(I + o, {C})"),
            ("umulhi","r = tl.umulhi(u, {C})"),("swizzle","r = tl.swizzle2d(pid, pid, {C}, 4, 2)"),
            ("ptr","r = tl.load(X + {C})"),("ptr_tile","r = tl.load(X + {C} + o)"),("ptr_int","r = tl.load(I + {C})"),
            ("ptr_sub","r = tl.load(X - {C})"),
            ("cast_c","r = tl.cast({C}, tl.int32) + pid"),("randint_seed","r = tl.randint({C}, o)"),
            ("randint_off","r = tl.randint(7, {C})"),("unary_then","r = -pid + {C}"),("paren","r = (pid) + ({C})"),
            ("gather_idx","r = tl.gather(l, o + {C}, 0)"),("abs_arg","r = tl.abs(i + {C})"),
            ("nested","r = (i + i) * (2 + {C})"),("both_const","r = pid + ({C} - 1)"),("const_pair","r = pid + {C} * 2"),
            ("host_store","tl.store(I + o, i + {C})"),("host_mask","r = tl.load(I + o, mask=(i + {C}) > 0)"),
            ("host_ptr","r = tl.load(X + (pid + {C}))"),("host_call","r = tl.sum(i + {C}, axis=0)"),
            ("host_other","r = tl.load(I + o, mask=o < 2, other=pid + {C})"),("host_cast","r = (pid + {C}).to(tl.int64)"),
            ("host_where_c","r = tl.where((i + {C}) > 0, i, i)"),("host_float","r = xf + (pid + {C})"),
            ("float_tensor","r = xf + {C}"),("float_mul","r = xf * {C}")]:
    op(n,s)
for n,(p,l) in {"host_range":("for q in range(pid + {C}):\n        r = q","for q in range(pid + {C}) {\n    r = q\n  }"),
                "range_bound":("for q in range({C}):\n        r = q","for q in range({C}) {\n    r = q\n  }"),
                "range_lo":("for q in range({C}, N):\n        r = q","for q in range({C}, N) {\n    r = q\n  }"),
                "range_step":("for q in range(0, N, {C}):\n        r = q","for q in range(0, N, {C}) {\n    r = q\n  }"),
                "host_if":("if pid + {C} > 0:\n        r = pid","if pid + {C} > 0 {\n    r = pid\n  }"),
                "host_while":("a = pid\n    while a + {C} < 3:\n        a = a + 1","a = pid\n  while a + {C} < 3 {\n    a = a + 1\n  }")}.items():
    K.append(("O_"+n,(),(p,l)))
def lit(c): return str(c) if c >= 0 else "-%d" % (-c)
