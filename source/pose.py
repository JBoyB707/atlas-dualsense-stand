"""Pose the MakeHuman body as the kneeling Farnese Atlas. World frame: mm, Z up, front -Y, his left +X."""
import numpy as np, json, sys
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
import body, fit
C = fit.CFG; unit = lambda v: np.asarray(v, float)/np.linalg.norm(v)
rx, ry, rz = [lambda a, i=i: Rot.from_rotvec(np.radians(a)*np.eye(3)[i]).as_matrix() for i in range(3)]
def frame(a, n): a = unit(a); n = np.asarray(n, float); n = unit(n-a*(n@a)); return np.stack([a, n, np.cross(a, n)], 1)
def turn(axis, rad): return Rot.from_rotvec(unit(axis)*rad).as_matrix()
def swing(a, b): a, b = unit(a), unit(b); c = np.cross(a, b); s = np.linalg.norm(c); return np.eye(3) if s < 1e-9 else turn(c, np.arctan2(s, a@b))
def twist_of(R, axis): q = Rot.from_matrix(R).as_quat(); return 2*np.arctan2(q[:3]@unit(axis), q[3])
MUSCLE = {"torso/torso-muscle-pectoral-incr": .55, "torso/torso-muscle-dorsi-incr": .9, "torso/torso-vshape-incr": .25, "stomach/stomach-tone-incr": 1., **{f"armslegs/{s}-{p}-muscle-incr": a for s in "lr" for p, a in (("upperarm", .8), ("lowerarm", .9), ("upperleg", .6), ("lowerleg", .7), ("upperarm-shoulder", .6))}}
class Figure:
    def __init__(s, cfg=C):
        s.c = cfg; V, s.F = body.load(); X = body.morph(V, .3, .7, MUSCLE); r = s.r = body.Rig(X); k = cfg["mm_per_unit"]; s.V = body.out(X, k); o = lambda p: body.out(p[None], k)[0]
        s.H = {b: o(r.head[b]) for b in r.names}; s.T = {b: o(r.tail[b]) for b in r.names}; s.n = 13380; s._proportion()
    def _kids(s, b): return [k for k in s.r.names if s.r.par[k] == b]
    def _sub(s, b): return [b]+[x for k in s._kids(b) for x in s._sub(k)]
    def _proportion(s):
        """Heroic proportions, done in the rest pose: stretches along bones, whole-part scales for hands and head."""
        c = s.c; M = {b: np.eye(3) for b in s.r.names}; ax = lambda b, k, rad=1.: rad*np.eye(3)+(k-rad)*np.outer(unit(s.T[b]-s.H[b]), unit(s.T[b]-s.H[b]))
        tx, ty = c["torso_bulk"]; ab, lb = c["arm_bulk"], c["leg_bulk"]
        for b in ("root", "pelvis.L", "pelvis.R", "spine05", "spine04", "spine03", "spine02", "spine01"): M[b] = np.diag([tx, ty, 1.])
        for b in ("neck01", "neck02", "neck03"): M[b] = ax(b, 1., c["neck_bulk"])
        for d in "LR":
            for b in ("upperarm01", "upperarm02"): M[f"{b}.{d}"] = ax(f"{b}.{d}", c["upper_arm_stretch"], ab)
            for b, k in (("lowerarm01", ab), ("lowerarm02", (ab+c["wrist_bulk"])/2)): M[f"{b}.{d}"] = ax(f"{b}.{d}", c["forearm_stretch"], k)
            for b in ("clavicle", "shoulder01"): M[f"{b}.{d}"] = ax(f"{b}.{d}", c["shoulder_stretch"], 1.1)
            for b in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02"): M[f"{b}.{d}"] = ax(f"{b}.{d}", 1., lb)
            for b in s._sub(f"wrist.{d}"): M[b] = np.eye(3)*c["hand_scale"]
            for b in s._sub(f"wrist.{d}"):
                if b.startswith("finger"): M[b] = ax(b, c["hand_scale"], c["hand_scale"]*c["finger_bulk"][int(b[6])-1]*(1, 1.03, 1.12)[int(b[8])-1])
            for b in s._sub(f"foot.{d}"): M[b] = np.eye(3)*c["foot_scale"]
        for b in s._sub("head"): M[b] = np.eye(3)*c["head_scale"]
        N = {}
        for b in s.r.order: p = s.r.par[b]; N[b] = s.H[b] if p is None else N[p]+M[p]@(s.H[b]-s.H[p])
        W = s.r.W; V = np.zeros_like(s.V)
        for i, b in enumerate(s.r.names):
            w = W[:, i]; k = w > 0
            if k.any(): V[k] += w[k, None]*((s.V[k]-s.H[b])@M[b].T+N[b])
        s.T = {b: N[b]+M[b]@(s.T[b]-s.H[b]) for b in s.r.names}; s.V, s.H = V, N
    def pose(s, q):
        """q: spine angles, head, clavicles, and per side the hand frame, elbow swivel, foot data."""
        r, H, T = s.r, s.H, s.T; G, P = {}, {}; loc = {b: np.eye(3) for b in r.names}; loc.update(q["local"]); s.twist = {}
        def fk(b, Rg=None):
            p = r.par[b]; G[b] = (np.eye(3) if p is None else G[p])@loc[b] if Rg is None else Rg; P[b] = q["root"] if p is None else P[p]+G[p]@(H[b]-H[p])
        limb = {f"{a}{i}.{d}" for a in ("upperarm0", "lowerarm0", "upperleg0", "lowerleg0") for i in "12" for d in "LR"}|{f"{a}.{d}" for a in ("wrist", "foot") for d in "LR"}
        below = {x for b in limb for x in s._sub(b)}
        for b in r.order:
            if b not in below: fk(b)
        for d in "LR":
            g = q[d]; sg = 1 if d == "L" else -1
            for kind, (b1, b2, c1, c2, e) in dict(arm=("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist"), leg=("upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot")).items():
                b1, b2, c1, c2, e = [f"{x}.{d}" for x in (b1, b2, c1, c2, e)]; par = r.par[b1]; S = P[par]+G[par]@(H[b1]-H[par]); a, b = np.linalg.norm(H[c1]-H[b1]), np.linalg.norm(H[e]-H[c1]); u, f = unit(H[c1]-H[b1]), unit(H[e]-H[c1])
                goal = g[kind+"_goal"]; end = goal["end"]; v = end-S; D = np.linalg.norm(v)
                if D > (a+b)*.995: print("REACH", kind, d, D.round(1), ">", (a+b).round(1)); v *= (a+b)*.995/D; D = (a+b)*.995; end = S+v
                x = (a*a-b*b+D*D)/(2*D); h = np.sqrt(max(a*a-x*x, 0)); m = np.asarray(goal["bend"], float); m = unit(m-v*(m@v)/(D*D)); E = S+v/D*x+m*h; U, Fd = unit(E-S), unit(end-E)
                n0 = np.cross(u, f) if kind == "arm" else np.array([1., 0, 0]); n1 = np.cross(U, Fd); full = frame(U, n1)@frame(u, n0).T; sw = swing(G[par]@u, U)@G[par]; tw = twist_of(full@sw.T, U)
                f0 = goal.get("root_twist", .25); s.twist[b1] = [(t, turn(U, tw*(f0+(1-f0)*t*t*(3-2*t)))@sw, S, H[b1]) for t in np.linspace(0, 1, 7)]; el = frame(Fd, n1)@frame(f, n0).T
                Re = goal["R"]; t2 = twist_of(Re@el.T, Fd); s.twist[c1] = [(t, turn(Fd, t2*t)@el, E, H[c1]) for t in np.linspace(0, 1, 7)]
                G[b1] = G[b2] = full; G[c1] = el; G[c2] = turn(Fd, t2)@el; P[b1] = S; P[b2] = S+full@(H[b2]-H[b1]); P[c1] = E; P[c2] = E+el@(H[c2]-H[c1]); G[e] = Re; P[e] = end
                for k in s._sub(e)[1:]:
                    p = r.par[k]; G[k] = q["abs"][k] if k in q["abs"] else G[p]@loc[k]; P[k] = P[p]+G[p]@(H[k]-H[p])
        s.G, s.P = G, P; return G, P
    def skin(s, mush=12, V=None, W=None):
        """Dual-quaternion skinning with twist spread along the limbs, then delta-mush."""
        V = s.V[:s.n] if V is None else V; W = s.r.W[:s.n] if W is None else W; cols, Rs, ts = [], [], []; done = set()
        for b1 in s.twist:
            b2 = b1.replace("01", "02"); w = W[:, s.r.names.index(b1)]+W[:, s.r.names.index(b2)]; done |= {b1, b2}; L = s.twist[b1]; e = {"upperarm01": "lowerarm01", "lowerarm01": "wrist", "upperleg01": "lowerleg01", "lowerleg01": "foot"}[b1[:-2]]+b1[-2:]; ax = s.H[e]-s.H[b1]; t = np.clip(((V-s.H[b1])@ax)/(ax@ax), 0, 1); n = len(L)-1; x = t*n
            for i, (_, Rm, P, H0) in enumerate(L): cols.append(w*np.clip(1-abs(x-i), 0, 1)); Rs.append(Rm); ts.append(P-Rm@H0)
        for i, b in enumerate(s.r.names):
            if b in done or not W[:, i].any(): continue
            cols.append(W[:, i]); Rs.append(s.G[b]); ts.append(s.P[b]-s.G[b]@s.H[b])
        w = np.stack(cols, 1); w = w/w.sum(1, keepdims=True); q = np.roll(Rot.from_matrix(np.array(Rs)).as_quat(), 1, 1); t = np.array(ts); tq = np.c_[np.zeros(len(t)), t]
        mul = lambda a, b: np.stack([a[..., 0]*b[..., 0]-a[..., 1]*b[..., 1]-a[..., 2]*b[..., 2]-a[..., 3]*b[..., 3], a[..., 0]*b[..., 1]+a[..., 1]*b[..., 0]+a[..., 2]*b[..., 3]-a[..., 3]*b[..., 2], a[..., 0]*b[..., 2]-a[..., 1]*b[..., 3]+a[..., 2]*b[..., 0]+a[..., 3]*b[..., 1], a[..., 0]*b[..., 3]+a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1]+a[..., 3]*b[..., 0]], -1)
        dq = .5*mul(tq, q); piv = q[w.argmax(1)]; sg = np.sign(piv@q.T); sg[sg == 0] = 1; ww = w*sg; a, bq = ww@q, ww@dq; n = np.linalg.norm(a, axis=1, keepdims=True); a, bq = a/n, bq/n
        cj = a*np.array([1, -1, -1, -1]); X = mul(mul(a, np.c_[np.zeros(len(V)), V]), cj)[:, 1:]+2*mul(bq, cj)[:, 1:]
        return s.mush(V, X, mush) if mush else X
    def nbr(s):
        import scipy.sparse as sp; E = np.sort(np.stack([s.F, np.roll(s.F, -1, 1)], 2).reshape(-1, 2), 1); E = np.unique(E, axis=0); A = sp.coo_matrix((np.ones(len(E)*2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(s.n, s.n)).tocsr(); return sp.diags(1/np.maximum(A.sum(1).A1 if hasattr(A.sum(1), "A1") else np.asarray(A.sum(1)).ravel(), 1))@A
    def mush(s, V0, X, it):
        A = s.nbr(); sm = lambda Y: [Y := .5*Y+.5*(A@Y) for _ in range(it)][-1]; F = s.F
        def fr(Y):
            n = np.zeros_like(Y); c = np.cross(Y[F[:, 2]]-Y[F[:, 0]], Y[F[:, 3]]-Y[F[:, 1]])
            for i in range(4): np.add.at(n, F[:, i], c)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); t = np.zeros_like(Y); d = Y[s.F[:, 1]]-Y[s.F[:, 0]]; np.add.at(t, F[:, 0], d); np.add.at(t, F[:, 1], d*0); m = np.linalg.norm(t, axis=1) < 1e-9; t[m] = (Y[s.any_n]-Y)[m]
            t -= n*(n*t).sum(1, keepdims=True); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12); return np.stack([t, n, np.cross(t, n)], 2)
        if not hasattr(s, "any_n"): s.any_n = np.zeros(s.n, int); s.any_n[F.ravel()] = np.roll(F, -1, 1).ravel()
        a, b = sm(V0), sm(X); d = np.einsum("nji,nj->ni", fr(a), V0-a); return b+np.einsum("nij,nj->ni", fr(b), d)
    # ---- hands
    def hand_rest(s, d):
        H, T = s.H, s.T; w = H[f"wrist.{d}"]; M = [H[f"finger{i}-1.{d}"] for i in (2, 3, 4, 5)]; a = unit(np.mean(M, 0)-w); l = M[0]-M[3]; l = unit(l-a*(l@a)); p = np.cross(a, l); e = T[f"finger3-3.{d}"]-M[1]; p = p if (e-a*(e@a))@p > 0 else -p
        return dict(w=w, M=M, a=a, l=l, p=p, B=np.stack([a, l, p], 1), palm=np.mean(M, 0)*.55+w*.45)
def solve_hand(s, d, centre, axis, normal, curl0=(24, 40, 22), spread=(4, 1, -2, -6), bite=.35, rfs=(2.3, 2.05, 1.9)):
    """Hand frame from a palm target, then finger curls so that every phalanx lies on the lift envelope of the grip."""
    h = s.hand_rest(d); a = unit(axis); p = np.asarray(normal, float); p = unit(p-a*(p@a)); sg = np.sign(np.linalg.det(h["B"])); l = np.cross(p, a)*np.sign(np.cross(h["p"], h["a"])@h["l"]); R = np.stack([a, l, p], 1)@h["B"].T
    wrist = np.asarray(centre)-R@(h["palm"]-h["w"]); at = lambda x: wrist+R@(x-h["w"]); absr = {}; k = s.c["hand_scale"]*s.c["mm_per_unit"]/22.3; cl = s.c["clearance"]-bite
    for i, sp in zip((2, 3, 4, 5), spread):
        J = [s.H[f"finger{i}-{j}.{d}"] for j in (1, 2, 3)]+[s.T[f"finger{i}-3.{d}"]]; base = at(J[0])
        nrm = R@h["p"]; lat = R@h["l"]; L = [np.linalg.norm(J[j+1]-J[j]) for j in range(3)]; r = np.array(rfs)*k*(1. if i < 5 else .88)
        def chain(x, sp=sp):
            d0 = turn(nrm, np.radians(x[3])*np.sign(np.cross(nrm, a)@lat))@a; ax = unit(np.cross(d0, nrm)); th = np.cumsum(np.radians(x[:3])); D = [turn(ax, t)@d0 for t in th]; Q = [base]
            for j in range(3): Q.append(Q[-1]+D[j]*L[j])
            return Q, D, ax
        def res(x):
            Q, D, _ = chain(x); pts, rr, wt = [], [], []
            for j in range(3):
                for t in (.35, .75, 1.) if j == 2 else (.5, 1.): pts.append(Q[j]*(1-t)+Q[j+1]*t); rr.append(r[j]); wt.append((.1, .1, .15, .3, .5, 1., 1.)[len(wt)])
            e = fit.swept(np.array(pts))-np.array(rr)-cl; return np.r_[np.where(e < 0, 2.5, np.array(wt))*e, .07*(x[:3]-np.array(curl0)), .5*(x[3]-sp)]
        x = least_squares(res, [*curl0, sp], bounds=([-12, 0, 0, -16], [75, 85, 60, 16])).x; Q, D, ax = chain(x)
        for j in range(3): dj = unit(J[j+1]-J[j]); lr = h["l"]; absr[f"finger{i}-{j+1}.{d}"] = np.stack([D[j], ax, np.cross(D[j], ax)], 1)@(lambda A: np.stack([dj, A, np.cross(dj, A)], 1))(unit(np.cross(dj, h["p"]))).T
        s.log = getattr(s, "log", {}); s.log[f"{d}{i}"] = (x.round(0), res(x)[:7].round(1))
    # thumb: along the back of the grip, tip resting on the envelope
    J = [s.H[f"finger1-{j}.{d}"] for j in (1, 2, 3)]+[s.T[f"finger1-3.{d}"]]; base = at(J[0]); L = [np.linalg.norm(J[j+1]-J[j]) for j in range(3)]; Rr = [R@unit(J[j+1]-J[j]) for j in range(3)]; nrm, lat = R@h["p"], R@h["l"]; ax0 = unit(np.cross(Rr[0], nrm))
    def chain(x):
        A = turn(nrm, np.radians(x[0]))@turn(ax0, np.radians(x[1])); ax = A@ax0; D = [A@Rr[0], turn(ax, np.radians(x[2]))@A@Rr[1], turn(ax, np.radians(x[2]+x[3]))@A@Rr[2]]; Q = [base]
        for j in range(3): Q.append(Q[-1]+D[j]*L[j])
        return Q, [A@R, turn(ax, np.radians(x[2]))@A@R, turn(ax, np.radians(x[2]+x[3]))@A@R]
    rt = np.array([2.6, 2.3, 2.0])*k
    def res(x): Q, _ = chain(x); e = fit.swept(np.array([Q[1]*.5+Q[2]*.5, Q[2], Q[2]*.4+Q[3]*.6, Q[3]]))-rt[[1, 1, 2, 2]]-cl; return np.r_[np.where(e < 0, 2.5, 1.)*e, .03*(x-np.array([0, 0, 10, 12]))]
    x = least_squares(res, [0, 5, 10, 10], bounds=([-35, -40, -15, -10], [35, 40, 45, 50])).x; _, D = chain(x); s.log[f"{d}1"] = (x.round(0), res(x)[:4].round(1))
    for j in range(3): absr[f"finger1-{j+1}.{d}"] = D[j]
    return dict(end=wrist, R=R), absr
