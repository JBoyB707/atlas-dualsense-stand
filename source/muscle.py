"""Muscle relief sculpted on the rest pose (Catmull-Clark level 2) as a height field, carried into any pose by the skinning.
Coordinates: torso in MakeHuman units (x, z) from the front F or the back B, or S(angle, z) round the trunk axis (0 front, 90 left side, 180 back).
Limbs: (t, angle): t runs 0..1 along the bone, angle 0 = front of the limb, 90 = outer side, 180 = back, -90 = inner side. Everything is given for his left side and mirrored."""
import numpy as np, trimesh, body
from scipy.spatial import cKDTree
unit = lambda v: np.asarray(v, float)/np.linalg.norm(v)
def spline(P, step):
    P = np.asarray(P, float)
    if len(P) == 2: n = max(int(np.linalg.norm(P[1]-P[0])/step), 2); return P[0]+(P[1]-P[0])*np.linspace(0, 1, n)[:, None]
    Q = np.r_[[2*P[0]-P[1]], P, [2*P[-1]-P[-2]]]; out = []
    for i in range(1, len(Q)-2):
        a, b, c, d = Q[i-1:i+3]; n = max(int(np.linalg.norm(c-b)/step), 2); t = np.linspace(0, 1, n, endpoint=False)[:, None]; out.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    return np.concatenate(out+[P[-1:]])
class Relief:
    def __init__(s, fig, level=2):
        s.fig = fig; s.k = fig.c["mm_per_unit"]; V, F = fig.V[:fig.n], fig.F; w = fig.r.W[:fig.n]
        for _ in range(level): V, F, (w,) = body.subdivide(V, F, [w])
        s.V, s.Fq, s.W = V, F, w/w.sum(1, keepdims=True); s.m = trimesh.Trimesh(V, body.tris(F), process=False); s.N = np.asarray(s.m.vertex_normals); s.ray = trimesh.ray.ray_pyembree.RayMeshIntersector(s.m); s.g = []; s.b = []; s.blocks = []; H = fig.H; s.limb = {}
        for nm, (a, b, c) in dict(arm=("upperarm01", "lowerarm01", "wrist"), leg=("upperleg01", "lowerleg01", "foot")).items():
            A, B, C = [H[x+".L"] for x in (a, b, c)]; u, f = unit(B-A), unit(C-B)
            if nm == "arm": e1 = unit(f-u*(f@u)); lat = np.cross(u, e1); lat = lat if lat@np.array([1, 0, .9]) > 0 else -lat; g1 = unit(-u+f*(u@f)); s.limb["ua"] = (A, u, np.linalg.norm(B-A), e1, lat); s.limb["fa"] = (B, f, np.linalg.norm(C-B), g1, lat)
            else:
                for q, (p0, d, L) in dict(th=(A, u, np.linalg.norm(B-A)), sh=(B, f, np.linalg.norm(C-B))).items(): e1 = np.array([0, -1., 0]); e1 = unit(e1-d*(e1@d)); lat = np.cross(d, e1); lat = lat if lat[0] > 0 else -lat; s.limb[q] = (p0, d, L, e1, lat)
    def part(s, *b): I = s.fig.r.names.index; return s.W[:, [I(x) for x in b]].sum(1)
    def hit(s, o, d):
        o, d = np.asarray(o, float), unit(d); l, r, t = s.ray.intersects_location(o[None], d[None], multiple_hits=True)
        if not len(l): return None
        i = np.argmin(((l-o)@d)); return l[i], s.m.face_normals[t[i]]
    def F(s, *p): return [s.hit((x*s.k, -80, z*s.k), (0, 1, 0)) for x, z in p]
    def B(s, *p): return [s.hit((x*s.k, 80, z*s.k), (0, -1, 0)) for x, z in p]
    def S(s, *p): return [s.hit((0, -.35*s.k, z*s.k), (np.sin(np.radians(a)), -np.cos(np.radians(a)), 0)) for a, z in p]
    def L(s, q, *p): A, d, L, e1, e2 = s.limb[q]; return [s.hit(A+d*t*L, e1*np.cos(np.radians(a))+e2*np.sin(np.radians(a))) for t, a in p]
    def _curve(s, pts):
        pts = [p for p in pts if p is not None]; P = np.array([p[0] for p in pts]); N = np.array([p[1] for p in pts]); c = spline(P, .4); n = N[cKDTree(P).query(c)[1]]; u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; return c, n, u
    def groove(s, pts, depth=.9, width=1.15, ends=(3., 3.)): s.g.append((*s._curve(pts), depth, width, ends))
    def belly(s, pts, height=1.2, radius=5., ends=(6., 6.), flat=1.): s.b.append((*s._curve(pts), height, radius, ends, flat))
    def block(s, x, z, w, h, A): s.blocks.append((x, z, w, h, A))
    def field(s):
        """Height in mm at every fine vertex. Grooves and bellies are joined with a p-norm, so crossings don't pile up."""
        X = np.abs(s.V[:, 0]); V = np.c_[X, s.V[:, 1:]]; N = np.c_[s.N[:, 0]*np.sign(s.V[:, 0]+1e-9), s.N[:, 1:]]; G = np.zeros(len(V)); Bp = np.zeros(len(V)); fade = lambda u, e: np.clip(u/max(e[0], .01), 0, 1)*np.clip((u[-1]-u)/max(e[1], .01), 0, 1)
        sm = lambda t: t*t*(3-2*t); zu = s.V[:, 2]/s.k; V[:, 2] += s.k*.055*np.tanh(s.V[:, 0]/2)*np.sin((zu-2.4)*2.1)*np.clip((4.3-zu)*4, 0, 1)*np.clip((zu-1.9)*3, 0, 1)*np.clip((1.1-X/s.k)*4, 0, 1)*(s.V[:, 1] < 0)   # left and right blocks don't line up
        for c, n, u, dep, wd, e in s.g:
            d, i = cKDTree(c).query(V, distance_upper_bound=3*wd); k = np.isfinite(d); q = np.zeros(len(V)); q[k] = dep*sm(fade(u, e))[i[k]]*np.exp(-(d[k]/wd)**2)*np.clip((N[k]*n[i[k]]).sum(1)*2, 0, 1); G += q**3
        for c, n, u, ht, R, e, fl in s.b:
            d, i = cKDTree(c).query(V, distance_upper_bound=R); k = np.isfinite(d); q = np.zeros(len(V)); q[k] = ht*sm(fade(u, e))[i[k]]*(1-(d[k]/R)**(2*fl))**2*np.clip((N[k]*n[i[k]]).sum(1)*2, 0, 1); Bp += q**2
        h = np.sqrt(Bp)-np.cbrt(G)
        for x, z, w, hh, A in s.blocks:
            r = ((np.abs(X/s.k-x)/w)**4+(np.abs(V[:, 2]/s.k-z)/hh)**4)**.25; h += A*np.clip(1-r**4, 0, 1)*np.clip(-N[:, 1]*2.5-.3, 0, 1)*(s.V[:, 1] < 0)
        return h
def sculpt(s):
    """The Farnese torso and limbs. g = groove, b = belly."""
    F, B, S, L, g, b, K = s.F, s.B, s.S, s.L, s.groove, s.belly, s.block
    # chest
    g(F((0, 6.0), (0, 5.4), (0, 4.9), (0, 4.45)), 1.25, 1.5, (4, 2)); b(F((.55, 5.55), (1.1, 5.3), (1.7, 5.35)), 1.9, 13, (3, 6), 1.3); b(F((.45, 4.85), (1.0, 4.72), (1.5, 4.95)), 1.7, 9, (3, 6), 1.3)
    g(F((.06, 4.42), (.45, 4.26), (.95, 4.2), (1.4, 4.42), (1.8, 4.8), (2.12, 5.12)), 1.35, 1.35, (2, 4)); g(F((1.42, 6.12), (1.75, 5.85), (2.05, 5.55), (2.3, 5.25)), 1.25, 1.25, (3, 3)); g(F((.2, 5.62), (.8, 5.72), (1.4, 5.95), (1.62, 6.0)), .45, 1.3)
    b(F((.24, 6.06), (.8, 6.12), (1.4, 6.24), (2.0, 6.42)), 1.1, 2.6, (2, 4)); g(F((.45, 6.3), (.95, 6.38), (1.5, 6.47)), .8, 1.7)
    # rectus abdominis: flat linked blocks
    g(F((0, 4.3), (0, 3.6), (0, 3.0), (0, 2.72)), 1.2, 1.3, (2, 1)); g(F((0, 2.38), (0, 1.9), (0, 1.35)), .7, 1.3, (1, 5))
    for z, w, h, A in ((4.03, .43, .22, 1.05), (3.50, .41, .30, 1.15), (2.93, .36, .27, .75), (2.12, .33, .54, .5)): K(.42 if z > 2.5 else .35, z, w, h, A)
    for z0, z1, d in ((3.78, 3.92, .75), (3.20, 3.12, .62), (2.64, 2.52, .38)): g(F((.06, z0), (.4, z0+.035), (.78, z1)), d, 1.25, (1.5, 2.5))
    g(F((.86, 4.02), (.82, 3.5), (.8, 3.0), (.76, 2.5), (.6, 1.9), (.36, 1.3)), 1.1, 1.35, (2, 6)); g(F((.12, 4.24), (.5, 4.12), (.84, 3.86), (1.08, 3.5), (1.26, 3.18)), .8, 1.4, (1, 4))
    # serratus steps, obliques, iliac line
    for i, z in enumerate((4.62, 4.24, 3.87, 3.52)): b(S((84-3*i, z+.2), (68-3*i, z+.04), (53-2*i, z-.2)), 1.35, 3.6, (2.5, 3)); g(S((84-3*i, z+.01), (67-3*i, z-.16), (51-2*i, z-.4)), .85, .95, (2, 2))
    b(S((52, 3.35), (62, 2.95), (76, 2.62)), 1.1, 6.5); b(S((112, 2.75), (88, 2.5), (66, 2.38), (50, 2.28)), 1.5, 5.2, (5, 4)); g(S((118, 2.42), (92, 2.12), (68, 1.98)), 1.1, 1.35, (4, 1)); g(F((1.42, 1.98), (1.15, 1.72), (.78, 1.32), (.42, .95)), 1.15, 1.4, (1, 4))
    # back: spinal groove, erectors, trapezius, scapula, infraspinatus and teres, latissimus
    g(B((0, 6.7), (0, 5.6), (0, 4.4), (0, 3.2), (0, 2.3)), 1.45, 1.7, (4, 5)); b(B((.42, 2.35), (.42, 3.1), (.45, 3.9), (.42, 4.6)), 1.8, 6, (5, 8)); g(B((.86, 2.6), (.9, 3.3), (.84, 3.95)), .8, 1.5)
    b(B((.4, 6.55), (.85, 6.3), (1.4, 6.28)), 1.5, 7.5, (4, 5)); b(B((.38, 5.75), (.6, 5.5), (.8, 5.75)), 1.1, 7); g(B((.08, 3.85), (.38, 4.5), (.7, 5.1), (.95, 5.55)), .95, 1.35, (2, 3))
    g(B((.95, 5.98), (1.35, 6.08), (1.8, 6.22), (2.2, 6.36)), 1.0, 1.4); g(B((.98, 5.9), (1.02, 5.4), (1.12, 4.95), (1.28, 4.66)), 1.15, 1.5, (2, 2)); b(B((1.25, 5.65), (1.6, 5.5), (2.0, 5.5)), 1.7, 7.5, (4, 4)); g(B((1.32, 4.72), (1.62, 4.98), (1.95, 5.2)), .9, 1.25); b(B((1.42, 4.85), (1.75, 5.05), (2.1, 5.22)), 1.2, 4)
    b(S((108, 4.65), (116, 4.2), (126, 3.7), (138, 3.2)), 1.9, 9, (4, 8)); g(S((98, 4.75), (103, 4.2), (110, 3.6), (120, 3.05)), 1.0, 1.3, (3, 5)); g(B((1.5, 3.35), (1.15, 2.95), (.72, 2.62)), .85, 1.4, (3, 3)); b(B((1.3, 2.85), (1.05, 2.6)), .8, 5)
    # deltoid in three heads
    b(L("ua", (-.12, 40), (.1, 48), (.32, 72)), 1.6, 11, (3, 7)); b(L("ua", (-.12, 92), (.1, 92), (.36, 90)), 1.9, 11, (3, 7)); b(L("ua", (-.1, 142), (.1, 134), (.32, 108)), 1.5, 11, (3, 7))
    g(L("ua", (-.1, 60), (.08, 66), (.28, 80)), .55, 1.8, (4, 4)); g(L("ua", (-.1, 122), (.08, 116), (.28, 100)), .55, 1.8, (4, 4)); g(L("ua", (.06, -8), (.2, 22), (.34, 52), (.47, 84)), 1.25, 1.3, (3, 2)); g(L("ua", (.06, 188), (.2, 160), (.34, 128), (.47, 96)), 1.2, 1.3, (3, 2))
    # biceps, brachialis, triceps horseshoe
    b(L("ua", (.26, -14), (.45, -10), (.62, -6), (.86, 0)), 2.7, 7.6, (6, 6), 1.2); g(L("ua", (.36, 6), (.52, 6), (.7, 6)), .5, 1.0); g(L("ua", (.44, 60), (.6, 60), (.78, 56), (.95, 44)), 1.2, 1.25, (3, 3)); g(L("ua", (.2, -72), (.45, -66), (.7, -62), (.95, -48)), 1.2, 1.3, (3, 3))
    b(L("ua", (.5, 80), (.68, 80), (.88, 72)), 1.1, 4); g(L("ua", (.45, 100), (.62, 100), (.84, 104)), 1.0, 1.15, (2, 3))
    b(L("ua", (.2, 132), (.4, 136), (.6, 142)), 2.2, 6.2, (4, 4)); b(L("ua", (.12, 214), (.36, 214), (.64, 210)), 2.3, 7, (4, 4)); g(L("ua", (.24, 176), (.4, 176), (.52, 176)), .9, 1.2); g(L("ua", (.92, 150), (.74, 148), (.6, 158), (.52, 176), (.62, 194), (.76, 204), (.92, 204)), 1.05, 1.25, (3, 3)); b(L("ua", (.7, 232), (.86, 226)), 1.1, 4)
    # forearm
    b(L("ua", (.82, 66), (.93, 62)), 1.6, 5, (3, 3)); b(L("fa", (.02, 52), (.16, 50), (.34, 46), (.55, 42)), 2.2, 5.8, (3, 9)); b(L("fa", (.08, 112), (.24, 116), (.46, 118)), 1.7, 5.2, (3, 7)); b(L("fa", (.04, -58), (.2, -66), (.42, -58)), 2.1, 7.2, (4, 8))
    g(L("fa", (.03, 84), (.2, 84), (.42, 80), (.62, 72)), 1.05, 1.1, (2, 5)); g(L("fa", (.12, 146), (.3, 148), (.55, 146), (.78, 140)), .85, 1.1, (3, 6)); g(L("fa", (.06, 186), (.28, 188), (.55, 186), (.8, 184)), 1.05, 1.2, (3, 6)); g(L("fa", (.08, 8), (.26, 8), (.5, 8), (.7, 8)), 1.05, 1.2, (2, 6)); g(L("fa", (.3, -34), (.5, -30), (.8, -22)), .6, 1.0, (3, 5))
    # thigh: rectus femoris, vastus lateralis, teardrop, sartorius, hamstrings
    b(L("th", (.2, 4), (.4, 2), (.62, 0), (.78, 0)), 2.0, 9, (6, 6), 1.2); b(L("th", (.2, 62), (.45, 60), (.68, 52), (.84, 42)), 2.2, 11, (6, 5), 1.2); b(L("th", (.62, -44), (.74, -46), (.87, -40)), 2.8, 7.2, (5, 3.5), 1.2); b(L("th", (.1, -62), (.3, -80), (.45, -92)), 1.3, 11)
    g(L("th", (.16, 32), (.4, 28), (.64, 24), (.85, 20)), 1.15, 1.45, (5, 3)); g(L("th", (.44, -26), (.6, -24), (.74, -20), (.88, -16)), 1.15, 1.35, (4, 2)); g(L("th", (.02, 40), (.14, 14), (.3, -22), (.48, -56), (.66, -78), (.86, -88), (.98, -88)), 1.05, 1.5, (3, 4)); g(L("th", (.2, 104), (.45, 102), (.7, 98), (.92, 92)), 1.05, 1.5, (5, 3))
    b(L("th", (.3, 150), (.55, 150), (.82, 142)), 1.7, 8.5, (6, 5)); b(L("th", (.3, 206), (.55, 208), (.84, 216)), 1.7, 8.5, (6, 5)); g(L("th", (.35, 180), (.6, 180), (.86, 180), (.98, 180)), 1.1, 1.6, (6, 2))
    # knee
    for a, z in ((0, 0),): b(L("th", (.985, a), (1.02, a)), 1.9, 5.6, (.1, .1), 2.2)
    g(L("th", (.90, -14), (.93, -36), (.985, -44), (1.035, -34)), .7, 1.4, (2, 2)); g(L("th", (.90, 14), (.93, 34), (.985, 42), (1.035, 32)), .7, 1.4, (2, 2)); g(L("th", (.905, -14), (.9, 0), (.905, 14)), .6, 1.1, (1, 1)); b(L("sh", (.035, 0), (.1, 1)), 1.1, 3, (1, 2))
    # lower leg: shin edge, tibialis, peroneus, the two calf heads, Achilles
    b(L("sh", (.1, 34), (.26, 36), (.5, 26)), 1.8, 8.5, (4, 12)); g(L("sh", (.12, 4), (.3, 4), (.5, 2)), .55, 2.2, (5, 12)); g(L("sh", (.14, 94), (.32, 94), (.55, 100)), .85, 2.0, (5, 10))
    b(L("sh", (.1, -138), (.24, -134), (.4, -138)), 2.9, 10, (5, 3.5), 1.3); b(L("sh", (.1, 142), (.22, 138), (.36, 142)), 2.4, 9, (5, 3.5), 1.3); g(L("sh", (.02, 180), (.2, 180), (.42, 180)), 1.2, 1.5, (2, 2)); g(L("sh", (.3, -78), (.42, -98), (.49, -130), (.46, -165), (.44, 180)), 1.15, 1.35, (3, 1)); g(L("sh", (.3, 104), (.38, 118), (.44, 145), (.43, 172), (.44, 180)), 1.1, 1.35, (3, 1))
    b(L("sh", (.56, 180), (.75, 180), (.97, 180)), 1.5, 3.2, (6, 2)); g(L("sh", (.6, 146), (.78, 142), (.96, 140)), .95, 1.35, (4, 3)); g(L("sh", (.6, -146), (.78, -142), (.96, -140)), .95, 1.35, (4, 3))
def neck(s):
    """Sternomastoid cords and the top edge of the trapezius."""
    F, B, g, b = s.F, s.B, s.groove, s.belly; k = s.k
    p = lambda x, y, z: s.hit(np.array([x, y, z])*k*3-np.array([0, -.45, z])*k*2, -(np.array([x, y, z])-np.array([0, -.45, z]))); q = [p(.56, -.35, 7.25), p(.5, -.62, 6.9), p(.34, -.8, 6.5), p(.13, -.9, 6.16)]
    b(q, 1.3, 2.9, (3, 2)); g([p(.2, -.95, 7.0), p(.18, -.9, 6.6), p(.05, -.9, 6.25)], .6, 1.2)
def bulk(fig, a1=.5, a2=.55, a3=.12):
    """Extra mass: the body's own forms amplified (base mesh), hands, feet and head left alone. Returns height per base vertex and the normals."""
    X = fig.V[:fig.n]; A = fig.nbr()
    def sm(Y, it):
        for _ in range(it): Y = .5*Y+.5*(A@Y)
        return Y
    n = trimesh.Trimesh(sm(X, 2), body.tris(fig.F), process=False).vertex_normals; s1, s2, s3 = sm(X, 3), sm(X, 20), sm(X, 90); I = fig.r.names.index; W = fig.r.W[:fig.n]; sel = lambda l: W[:, [I(b) for b in l]].sum(1)
    m = np.clip(1-1.2*sel(fig._sub("neck02"))-1.2*sel([b for d in "LR" for b in fig._sub(f"wrist.{d}")+fig._sub(f"foot.{d}")]), 0, 1)*(1-.8*sel(["pelvis.L", "pelvis.R", "root"])); leg = sel([f"{x}.{d}" for d in "LR" for x in ("upperleg01", "upperleg02", "lowerleg01", "lowerleg02")]); m = sm((m*(1-.45*leg))[:, None], 5)[:, 0]
    return m*(a1*((X-s1)*n).sum(1)+a2*((s1-s2)*n).sum(1)+a3*((s2-s3)*n).sum(1)), n

def tension(r, fig):
    """Per-vertex gain: he is lifting, so shoulders, upper back, triceps, forearms and the planted thigh are the tensest; the folded knee is calm."""
    P = r.part; g = np.ones(len(r.V)); g += .15*P(*[f"{b}.{d}" for d in "LR" for b in ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "shoulder01", "clavicle")])+.10*P("upperleg01.L", "upperleg02.L")-.10*P("lowerleg01.R", "lowerleg02.R", "lowerleg01.L", "lowerleg02.L")
    k = fig.H["lowerleg01.R"]; d = np.linalg.norm(r.V-k, axis=1); g = g*(1-.6*np.exp(-(d/15)**2))
    for s in "LR": g = g*(1-.75*np.exp(-(np.linalg.norm(r.V-fig.H[f"lowerarm01.{s}"], axis=1)/10)**2))
    return g
def soften(A, Q, it=2, lam=.5):
    """Marble edges: a light Laplacian pass, with the lost volume given back (Taubin)."""
    import scipy.sparse as sp
    n = len(A); E = np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2); M = sp.coo_matrix((np.ones(len(E)*2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); M = sp.diags(1/np.maximum(np.asarray(M.sum(1)).ravel(), 1))@M; Y = A.copy()
    for _ in range(it): Y = Y+lam*(M@Y-Y); Y = Y-(lam*.9)*(M@Y-Y)*.6
    return Y
def smooth_near(A, Q, spots, it=60):
    """Strong smoothing round given points (mm, radius): inner elbows, back of the knee."""
    import scipy.sparse as sp
    m = np.zeros(len(A))
    for c, r in spots: m = np.maximum(m, np.exp(-(np.linalg.norm(A-c, axis=1)/r)**4))
    n = len(A); E = np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2); M = sp.coo_matrix((np.ones(len(E)*2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr(); M = sp.diags(1/np.maximum(np.asarray(M.sum(1)).ravel(), 1))@M; Y = A.copy(); m = m[:, None]
    for _ in range(it): Y = Y+.6*m*(M@Y-Y)
    return Y
def elbows(fig):
    """Centre of each inner elbow: from the joint towards the inside of the bend."""
    out = []
    for d in "LR":
        S, E, H = [fig.P[f"{b}.{d}"] for b in ("upperarm01", "lowerarm01", "wrist")]; v = unit(S-E)+unit(H-E); out.append((E+unit(v)*8, 9.))
    return out
