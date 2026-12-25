"""Turn the simulated sheets into thick, marble-soft solids: cloak, loin cloth with rolled waistband, and the cloak roll that carries the controller."""
import numpy as np, trimesh, body, fit, scipy.sparse as sp
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
def relax(V, F, it, lam=.5):
    """Laplacian smoothing; border points only follow their border neighbours, so hems get clean lines."""
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); u, c = np.unique(e, axis=0, return_counts=True); b = u[c == 1]; n = len(V); isb = np.zeros(n, bool); isb[b] = True; inner = u[~(isb[u[:, 0]] | isb[u[:, 1]])]; mix = u[isb[u[:, 0]] ^ isb[u[:, 1]]]; mix = np.where(isb[mix[:, :1]], mix[:, ::-1], mix)
    r = np.r_[b[:, 0], b[:, 1], inner[:, 0], inner[:, 1], mix[:, 0]]; k = np.r_[b[:, 1], b[:, 0], inner[:, 1], inner[:, 0], mix[:, 1]]; M = sp.coo_matrix((np.ones(len(r)), (r, k)), shape=(n, n)).tocsr(); M = sp.diags(1/np.maximum(np.asarray(M.sum(1)).ravel(), 1))@M; keep = np.asarray(M.sum(1)).ravel() == 0
    for _ in range(it): Y = M@V; Y[keep] = V[keep]; V = V+lam*(Y-V)
    return V, b
def dense(V, F, step): 
    m = trimesh.Trimesh(V, F, process=False); n = int(m.area/step**2*2.2); p, i = trimesh.sample.sample_surface(m, n, seed=1); return p, i
def solid(points, radius, h=.7, soft=.9, extra=None):
    """Closed mesh of everything within radius (number or per point) of the points."""
    r = np.broadcast_to(np.asarray(radius, float), (len(points),)); pad = r.max()+3; lo = points.min(0)-pad; n = np.ceil((points.max(0)+pad-lo)/h).astype(int); I = np.round((points-lo)/h).astype(int); near = np.zeros(n, bool); near[tuple(I.T)] = True; near = nd.distance_transform_edt(~near) < pad/h; q = np.argwhere(near); d, j = cKDTree(points).query(q*h+lo, k=1, workers=2); f = np.full(n, -3., np.float32); f[near] = r[j]-d; f = nd.gaussian_filter(f, soft/h); v, g, _, _ = marching_cubes(f, 0.); m = trimesh.Trimesh(v*h+lo, g[:, ::-1], process=False)
    if m.volume < 0: m.invert()
    return m
def loop(V, b):
    """Order border edges into closed loops."""
    import networkx as nx
    return [np.array(c) for c in nx.cycle_basis(nx.Graph(b.tolist())) if len(c) > 20]
def waistline(p, near, n):
    """Smooth open or closed curve along the longest run of border points that lie on the waist."""
    near = nd.binary_closing(np.tile(near, 3), iterations=6)[len(near):2*len(near)] if not near.all() else near
    if near.all(): return smoothloop(p, n, 9)
    k = np.argmin(near); p, near = np.roll(p, -k, 0), np.roll(near, -k); lab, m = nd.label(near); j = np.argmax(np.bincount(lab)[1:])+1; p = p[lab == j]; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, c[-1], n); print("waistline length", c[-1].round(0), "ends", p[0].round(0), p[-1].round(0)); return nd.gaussian_filter1d(np.stack([np.interp(t, c, p[:, i]) for i in range(3)], 1), 9, axis=0, mode="nearest")
def smoothloop(p, n, s): 
    p = np.r_[p, p[:1]]; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, c[-1], n, endpoint=False); q = np.stack([np.interp(t, c, p[:, i]) for i in range(3)], 1); return nd.gaussian_filter1d(q, s, axis=0, mode="wrap")
def make(sim, inp, fig, A, tris):
    D, I = np.load(sim), np.load(inp); out = {}
    C, F = relax(D["cloak"], body.tris(D["cloakq"]), 5, .5)[0], body.tris(D["cloakq"]); p, _ = dense(C, F, .5); b = relax(C, F, 0)[1]; e = np.unique(b); e = e[(C[e, 2] < 46) & (C[e, 1] > 20)]; k = np.concatenate([np.linspace(C[i], [C[i, 0], C[i, 1], 15.], 60) for i in np.unique(b)[C[np.unique(b), 2] < 26]]); s = C[b[(C[b, 2] < 26).all(1)]]; s = np.concatenate([s[:, 0]*(1-u)+s[:, 1]*u for u in np.linspace(0, 1, 6)]); hem = np.concatenate([np.c_[s[:, 0], s[:, 1], s[:, 2]*(1-u)+15*u] for u in np.linspace(0, 1, 24)]); p = np.r_[p, k, hem]   # the hem runs down into the plinth
    foot = np.clip((30-p[:, 2])/10, 0, 1); out["cloak"] = solid(p, 1.4+.5*foot, soft=.9)
    # loin cloth: folds that sweep down and across from a gather at his left hip
    S, SF = D["skirt"], D["skirtf"]; S, b = relax(S, SF, 12, .5); w = I["waist"]; m = trimesh.Trimesh(S, SF, process=False); N = np.array(m.vertex_normals); c0 = S.mean(0); N *= np.sign(((S-c0)*N).sum(1).mean()); L = fig["G"]["root"]; q = (S-fig["P"]["root"])@L; th = np.arctan2(q[:, 0], -q[:, 1]); g = 1.05; dt = np.angle(np.exp(1j*(th-g))); u = dt*(1+.012*w)*7.5+.055*w*np.sign(dt)+.5*np.sin(3*dt); fold = (1-np.abs(np.sin(u)))**1.2; amp = np.clip(w/16, .25, 1)*2.3; mask = np.ones(len(S), bool)
    S = S+N*(.3+fold*amp)[:, None]; p, i = dense(S, SF, .5); out["loin"] = solid(p, 1.35, soft=.8)
    lp = max(loop(S, b), key=lambda l: (w[l] < 3).sum()); near = w[lp] < 3; W0 = waistline(S[lp], near, 700); T = np.gradient(W0, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); up = L[:, 2]; B = np.cross(T, up); B /= np.linalg.norm(B, axis=1, keepdims=True); O = np.sign(((W0-W0.mean(0))*B).sum(1).mean()); a = np.linspace(0, 2*np.pi, 700, endpoint=False); rope = []
    s_ = np.linspace(0, 1, 700); end = np.clip(np.minimum(s_, 1-s_)*14, 0, 1)**.5
    for q0, r0 in ((-2.6, .7), (-.9, 1.5), (.9, 1.3), (2.5, .6)): wob = .7*np.sin(s_*19+q0*2)+.45*np.sin(s_*43+q0*5); rope.append(W0+O*B*((r0+.35*np.sin(s_*31+q0*3))*end)[:, None]+up*((q0+wob)*(.45+.55*end)-.3)[:, None])
    rope = np.concatenate(rope); out["belt"] = solid(rope, 1.25, h=.6, soft=.45)
    # the cloak roll behind the neck: twisted folds from the left shoulder across the nape, tapering into the cloak at both ends
    t = np.linspace(0, 1, 260); X = -30+82*t; top = cKDTree(A[:, :2]); path = []
    for x in X:
        y = np.interp(x, [-30, -10, 15, 35, 52], [10, 4, 2, -3, -10]); k = top.query_ball_point([x, y], 2.2); z = A[k, 2].max() if len(k) else np.nan; path.append([x, y, z])
    path = np.array(path); bad = np.isnan(path[:, 2]); path[bad, 2] = np.interp(X[bad], X[~bad], path[~bad, 2]); path[:, 2] = nd.gaussian_filter1d(path[:, 2], 8); q = path.copy(); gap = np.array([0.]*len(q)); zz = np.arange(0, 40, .5)
    for i, r in enumerate(q): e = fit.swept(np.c_[np.full(80, r[0]), np.full(80, r[1]), r[2]+zz]); gap[i] = zz[np.argmax(e < .7)] if (e < .7).any() else 40
    gap = nd.gaussian_filter1d(gap, 5); print("roll: gap skin to controller along x", dict(zip(X[::32].round(0), gap[::32].round(1)))); env = np.sin(np.pi*np.clip(t, .0, 1))**.45; H = np.clip(gap*1.12, 3, 30); pts, rad = [], []
    for s in range(5):
        ph = 2*np.pi*(.42*t+s/5)+.5*np.sin(t*7+s*2.1); ry = (4.4+.2*H)*env*(1+.12*np.sin(t*9+s*1.7)); rz = H*.46*env; pts.append(np.c_[q[:, 0], q[:, 1]+ry*np.cos(ph), q[:, 2]+H*.42*env+rz*np.sin(ph)-(1-env)*2.5]); rad.append((1.7+.105*H)*np.clip(env*1.15, .5, 1))
    for dy in (-6, 0, 6): pts.append(np.c_[q[:, 0], q[:, 1]+dy*env, q[:, 2]+H*.14*env-(1-env)*2.5]); rad.append((H*.2+1)*env+.8)
    pts.append(np.c_[q[:, 0], q[:, 1], q[:, 2]+H*.4*env-(1-env)*2.5]); rad.append((H*.34+1)*env+.8)
    # close the hollow under the roll and wrap the cloak's front edge in a soft fold
    h2 = np.minimum(H, 24)*env
    for dy in (-5, -1.5, 2):
        for u in np.linspace(.05, .62, 7): w0 = np.sqrt(1-(u-.3)**2/.36); pts.append(np.c_[q[:, 0], q[:, 1]+dy*w0*env, q[:, 2]+u*h2-(1-env)*2.5]); rad.append(1.+2.2*env)
    for s, (dy, u, r0) in enumerate(((-9.5, .70, 3.1), (-11.0, .47, 3.0), (-11.0, .25, 2.7), (-9.0, .05, 2.4))): wv = .09*np.sin(t*(7+2*s)+s*2.3); pts.append(np.c_[q[:, 0], q[:, 1]+(dy+1.2*np.sin(t*9+s*1.9))*(.35+.65*env), q[:, 2]+(u+wv)*h2-(1-env)*2.5]); rad.append((r0+.5*np.sin(t*8+s*2.1))*(.35+.65*env))
    for (p0, p1, r0) in (((2, -13), (36, -21), 3.2), ((8, -15), (33, -26), 2.8), ((14, -12), (42, -15), 3.4)):   # folds that run from the roll into the swag, across the sheet's corner
        w_ = np.linspace(0, 1, 60); xy = np.array(p0)*(1-w_)[:, None]+np.array(p1)*w_[:, None]; z_ = np.array([A[k, 2].max() if len(k := top.query_ball_point(p, 2.2)) else np.nan for p in xy]); b_ = np.isnan(z_); z_[b_] = np.interp(w_[b_], w_[~b_], z_[~b_]); z_ = nd.gaussian_filter1d(np.minimum(z_, 182.), 4); pts.append(np.c_[xy, z_+r0*.8+3.5*np.sin(np.pi*w_)]); rad.append(r0*(.75+.25*np.sin(np.pi*w_)))
    out["roll"] = solid(np.concatenate(pts), np.concatenate(rad), soft=.8)
    # folded loops hanging in front of his left shoulder
    order = np.argsort(A[:, 1]); front = A[order[:]]; tree = cKDTree(A[:, [0, 2]]); pts, rad = [], []
    for u in np.linspace(0, 1, 46):   # one pleated swag: four ridges on a continuous sheet
        k = u*4; x0, x1, zb, r = 18+9*u, 48-6*u, 141+25*u, 1.15+1.5*(.5+.5*np.cos(2*np.pi*k))**1.5
        a = np.linspace(0, 1, 120); x = x0+(x1-x0)*(.5-.5*np.cos(np.pi*a))+1.2*np.sin(a*9+k); top = 178.; z = top-(top-zb)*np.sin(np.pi*a)**.62; y = []
        for p in zip(x, z): n = tree.query_ball_point(p, 2.); n = [m for m in n if A[m, 1] > -48]; y.append(A[n, 1].min() if n else np.nan)
        y = np.array(y); b = np.isnan(y); y[b] = np.interp(a[b], a[~b], y[~b]); y = nd.gaussian_filter1d(y, 5)-r*.5-.5*k*np.sin(np.pi*a); pts.append(np.c_[x, y, z]); rad.append(np.full(120, r))
    out["loops"] = solid(np.concatenate(pts), np.concatenate(rad), h=.6, soft=.55)
    return out
if __name__ == "__main__":
    import sys, pathlib, pickle
    W = pathlib.Path(sys.argv[1]); z = np.load(W/"posed.npz"); r = make(W/"cloth_out.npz", W/"cloth_in.npz", pickle.load(open(W/"fig.pkl", "rb")), z["A"], None); pickle.dump({k: (np.asarray(m.vertices), np.asarray(m.faces)) for k, m in r.items()}, open(W/"cloth.pkl", "wb"))
    for k, m in r.items(): print(k, len(m.faces), "closed", m.is_watertight, m.bounds.round(0).tolist(), "volume cm3", round(m.volume/1000, 1), "in path", int((fit.swept(np.asarray(m.vertices)) < 0).sum()))
