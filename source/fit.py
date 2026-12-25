"""The controller as a signed distance field: ctl(p) for the seated body, swept(p) for the body plus its straight-up lift path."""
import pathlib, numpy as np, trimesh, json
from scipy import ndimage as nd
HERE = pathlib.Path(__file__).resolve().parent; CFG = json.load(open(HERE/"config.json")); WORK = HERE.parent/"work"
T = np.radians(CFG["tilt_deg"]); O = np.array(CFG["controller_origin"], float); R = np.array([[1, 0, 0], [0, np.cos(T), -np.sin(T)], [0, np.sin(T), np.cos(T)]])
world = lambda q: O+np.asarray(q, float)@R.T
local = lambda p: (np.asarray(p, float)-O)@R
H = .75; LO = np.array([-105., -80, 130]); N = np.array([281, 188, 200])
def place(name):
    """ctl.stl / st.stl were made at origin (0,-47,160) and 18 degrees; move them to the configured seat."""
    m = trimesh.load(WORK/name); a = np.radians(18); R0 = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); m.vertices = world((m.vertices-[0, -47, 160])@R0); return m
def _grid():
    f = WORK/("sdf_%g_%g_%g_%g.npz" % (*O, CFG["tilt_deg"]))
    if f.exists(): z = np.load(f); return z["a"], z["b"]
    m = place("ctl.stl"); x, y = [LO[i]+H*np.arange(N[i]) for i in (0, 1)]; X, Y = np.meshgrid(x+1e-4, y+1e-4, indexing="ij"); o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 100.)], 1)
    loc, ri, _ = m.ray.intersects_location(o, np.tile([0, 0, 1.], (len(o), 1)), multiple_hits=True); occ = np.zeros((N[0]*N[1], N[2]), np.int16); sw = np.zeros_like(occ, bool)
    k = np.clip(np.ceil((loc[:, 2]-LO[2])/H).astype(int), 0, N[2]-1); od = np.lexsort((loc[:, 2], ri)); r, k = ri[od], k[od]; first = np.r_[True, r[1:] != r[:-1]]; n = np.arange(len(r)); start = np.maximum.accumulate(np.where(first, n, 0)); np.add.at(occ, (r, k), np.where((n-start) % 2 == 0, 1, -1))
    occ = np.cumsum(occ, 1) > 0; zz = LO[2]+H*np.arange(N[2]); sw = np.maximum.accumulate(occ, 1)
    sd = lambda a: (nd.distance_transform_edt(~a)-nd.distance_transform_edt(a)).astype(np.float32)*H+np.where(a, .5, -.5).astype(np.float32)*H
    a, b = [sd(q.reshape(N)) for q in (occ, sw)]; np.savez(f, a=a, b=b); return a, b
A, B = _grid()
def _s(g, p): return nd.map_coordinates(g, ((np.asarray(p, float)-LO)/H).T, order=1, mode="nearest", output=np.float64)
ctl = lambda p: _s(A, p)
swept = lambda p: _s(B, p)
def grad(f, p, e=1.): p = np.asarray(p, float); g = np.stack([f(p+e*d)-f(p-e*d) for d in np.eye(3)], -1); return g/np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
