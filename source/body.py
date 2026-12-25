"""MakeHuman CC0 body: load, morph, skeleton, Catmull-Clark. Native frame: Y up, faces +Z, decimetres. out() turns it to Z up, front -Y."""
import json, pathlib, numpy as np
D = pathlib.Path(__file__).resolve().parents[2]/"downloads/makehuman"
def load():
    V, body = [], []; g = None
    for l in open(D/"3dobjs/base.obj"):
        p = l.split()
        if not p: continue
        if p[0] == "v": V.append([float(x) for x in p[1:4]])
        elif p[0] == "g": g = p[1]
        elif p[0] == "f" and g == "body": body.append([int(x.split("/")[0])-1 for x in p[1:]])
    return np.array(V), np.array(body)
def target(name, n=19158):
    d = np.zeros((n, 3))
    for l in open(D/"targets"/(name+".target")):
        if l[0] in "#\n": continue
        p = l.split(); d[int(p[0])] = [float(x) for x in p[1:4]]
    return d
def morph(V, old_body=.25, old_face=.55, extra=None):
    """Muscular, ideally proportioned man; the face older than the body."""
    M = lambda a: target("macrodetails/caucasian-male-"+a)+target(f"macrodetails/universal-male-{a}-maxmuscle-averageweight")+target(f"macrodetails/proportions/male-{a}-maxmuscle-averageweight-idealproportions")
    y, o = M("young"), M("old"); neck = V[:, 1]; k = np.clip((neck-5.9)/.9, 0, 1); k = k*k*(3-2*k); w = (old_body+(old_face-old_body)*k)[:, None]
    R = V+y*(1-w)+o*w
    for t, a in (extra or {}).items(): R = R+a*target(t)
    return R
class Rig:
    def __init__(s, V):
        j = json.load(open(D/"rigs/default.mhskel")); s.J = {k: V[i].mean(0) for k, i in j["joints"].items()}; b = j["bones"]; s.par = {k: q["parent"] for k, q in b.items()}
        s.head = {k: s.J[q["head"]] for k, q in b.items()}; s.tail = {k: s.J[q["tail"]] for k, q in b.items()}; s.plane = {k: np.array([s.J[p] for p in j["planes"][q["rotation_plane"]]]) for k, q in b.items() if isinstance(q["rotation_plane"], str)}
        w = json.load(open(D/"rigs/default_weights.mhw"))["weights"]; s.names = list(b); n = len(V); s.W = np.zeros((n, len(s.names)), np.float32)
        for k, l in w.items():
            for i, x in l: s.W[i, s.names.index(k)] = x
        t = s.W.sum(1, keepdims=True); s.W = np.where(t > 0, s.W/np.maximum(t, 1e-9), 0); s.W[t[:, 0] == 0, s.names.index("root")] = 1
        s.order = []; todo = list(s.names)
        while todo:
            for k in list(todo):
                if s.par[k] is None or s.par[k] in s.order: s.order.append(k); todo.remove(k)
def subdivide(V, F, data=()):
    """One Catmull-Clark step on quads with open borders. data: arrays per vertex, carried linearly the same way."""
    n = len(V); nf = len(F); E = np.sort(np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2), 1); U, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); ne = len(U)
    fe = inv.reshape(nf, 4); fid = np.repeat(np.arange(nf), 4); bd = cnt == 1
    def step(X, smooth=True):
        X = np.asarray(X, float); X = X[:, None] if X.ndim == 1 else X; fp = X[F].mean(1); mid = X[U].mean(1); acc = np.zeros((ne, X.shape[1])); np.add.at(acc, inv, fp[fid]); ep = np.where(bd[:, None], mid, (mid*2+acc)/4 if smooth else mid)
        if not smooth: return np.concatenate([X, ep, fp])
        val = np.bincount(U.ravel(), minlength=n); Q = np.zeros_like(X); np.add.at(Q, F.ravel(), np.repeat(fp, 4, 0)); fv = np.maximum(np.bincount(F.ravel(), minlength=n), 1); Q /= fv[:, None]
        Rm = np.zeros_like(X); np.add.at(Rm, U[:, 0], mid); np.add.at(Rm, U[:, 1], mid); vv = np.maximum(val, 1)[:, None]; Rm = Rm/vv; vp = (Q+2*Rm+(vv-3)*X)/vv
        b = np.zeros(n, bool); b[U[bd].ravel()] = True; S = np.zeros_like(X); np.add.at(S, U[bd][:, 0], X[U[bd][:, 1]]); np.add.at(S, U[bd][:, 1], X[U[bd][:, 0]]); vp[b] = (6*X[b]+S[b])/8
        lone = val == 0; vp[lone] = X[lone]; return np.concatenate([vp, ep, fp])
    a, b, c, d = F.T; e = fe+n; f = np.arange(nf)+n+ne; NF = np.concatenate([np.stack([F[:, i], e[:, i], f, e[:, i-1]], 1) for i in range(4)])
    return step(V), NF, [step(x, False) for x in data]
def tris(F): return np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
def out(V, s=1.): return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)*s

def clip(V, T, s):
    """Cut a triangle mesh along the zero line of a per-vertex field and keep s > 0. Returns vertices, triangles and the field."""
    V, T, s = np.asarray(V, float), np.asarray(T), np.asarray(s, float); p = s[T] > 0; k = p.sum(1); out = [T[k == 3]]; pts = [V]; n = len(V)
    for c in (1, 2):
        m = k == c; t = T[m]
        if not len(t): continue
        i = np.argmax(p[m] if c == 1 else ~p[m], 1); r = np.arange(len(t)); a, b, d = t[r, i], t[r, (i+1) % 3], t[r, (i+2) % 3]; f = lambda u, v: V[u]+(V[v]-V[u])*(s[u]/(s[u]-s[v]))[:, None]; pts += [f(a, b), f(a, d)]; e, g = n+np.arange(len(t)), n+len(t)+np.arange(len(t)); n += 2*len(t)
        out += [np.stack([a, e, g], 1)] if c == 1 else [np.stack([e, b, d], 1), np.stack([e, d, g], 1)]
    P = np.concatenate(pts); s2 = np.r_[s, np.zeros(len(P)-len(V))]; return P, np.concatenate(out), s2
