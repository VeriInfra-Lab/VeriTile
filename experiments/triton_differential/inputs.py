# Shared by the model evaluator and the GPU runner.
LEN = 16
def pad(v, fill): return list(v) + [fill] * (LEN - len(v))
SETS = {
 "A": dict(X=[1.5, -2.0, 0.0, 3.25], I=[3, -7, 0, 100], L=[5, -9, 2**40, -2**40], U=[7, 0, 4000000000, 1],
           B=[200, 0, 255, 17], H=[-300, 5, 32767, -32768], N=3, M=5),
 "B": dict(X=[0.5, -0.5, 100.0, -100.75], I=[2**31-1, -2**31, -1, 1], L=[2**63-1, -2**63, -1, 1],
           U=[2**32-1, 0, 1, 2**31], B=[255, 128, 1, 0], H=[32767, -32768, -1, 1], N=-2, M=-3),
 "C": dict(X=[1.0, 2.0, 3.0, 4.0], I=[1, 2, 3, 4], L=[1, 2, 3, 4], U=[1, 2, 3, 4], B=[1, 2, 3, 4],
           H=[1, 2, 3, 4], N=7, M=6),
}
BUFS = ["X", "I", "L", "U", "B", "H", "O", "F"]
def memory(name):
    s = SETS[name]
    m = {k: pad(s[k], 0.0 if k == "X" else 0) for k in "XILUBH"}
    m["O"] = [0] * LEN; m["F"] = [0.0] * LEN
    return m
