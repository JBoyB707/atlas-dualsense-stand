"""Fuse every overlapping solid into one skin, cut the controller's lift path, decimate. Coverage voxels from exact z crossings, winding > 0."""
import sys, pathlib, time; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, trimesh, pickle, numba as nb, fast_simplification as fs, body, fit, plinth
from scipy import ndimage as nd
from skimage.measure import marching_cubes
@nb.njit(cache=True)
def count(V, F, x0, y0, d, nx, ny, C, H, Z, start):
    """Pass 1 (H empty): hits per column. Pass 2: store signed z crossings."""
    fill = len(H) > 0
    for f in range(len(F)):
        a, b, c = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]; ar = (b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])
        if ar == 0: continue
        i0 = max(0, int(np.ceil((min(a[0], b[0], c[0])-x0)/d))); i1 = min(nx-1, int(np.floor((max(a[0], b[0], c[0])-x0)/d))); j0 = max(0, int(np.ceil((min(a[1], b[1], c[1])-y0)/d))); j1 = min(ny-1, int(np.floor((max(a[1], b[1], c[1])-y0)/d)))
        for i in range(i0, i1+1):
            x = x0+i*d
            for j in range(j0, j1+1):
                y = y0+j*d; u = ((b[0]-x)*(c[1]-y)-(c[0]-x)*(b[1]-y))/ar; v = ((c[0]-x)*(a[1]-y)-(a[0]-x)*(c[1]-y))/ar; w = 1-u-v
                if u < 0 or v < 0 or w < 0: continue
                k = i*ny+j
                if fill: Z[start[k]+C[k]] = u*a[2]+v*b[2]+w*c[2]; H[start[k]+C[k]] = -1 if ar > 0 else 1
                C[k] += 1
@nb.njit(cache=True)
def cover(C, H, Z, start, nx, ny, ss, z0, h, G):
    bad = 0; nz = G.shape[2]; q = 1./(ss*ss)
    for i in range(nx):
        for j in range(ny):
            k = i*ny+j; n = C[k]
            if n == 0: continue
            s = start[k]; o = np.argsort(Z[s:s+n]); w = 0; zin = 0.
            for t in o:
                p = w; w += H[s+t]
                if p <= 0 and w > 0: zin = Z[s+t]
                elif p > 0 and w <= 0:
                    a, b = (zin-z0)/h, (Z[s+t]-z0)/h; a = max(a, 0.); b = min(b, nz*1.)
                    for m in range(int(a), min(int(np.ceil(b)), nz)): G[i//ss, j//ss, m] += q*max(0., min(b, m+1.)-max(a, m*1.))
            if w != 0: bad += 1
    return bad
def voxels(parts, h, ss=3, pad=2):
    V, F, n = [], [], 0
    for v, f in parts: V.append(np.asarray(v, float)); F.append(np.asarray(f, np.int64)+n); n += len(v)
    V, F = np.concatenate(V), np.concatenate(F); lo = V.min(0)-pad*h; N = np.ceil((V.max(0)+pad*h-lo)/h).astype(int); d = h/ss; nx, ny = N[0]*ss, N[1]*ss; x0, y0 = lo[0]+d*.5+1.37e-5, lo[1]+d*.5+2.11e-5; C = np.zeros(nx*ny, np.int32); e = np.zeros(0, np.int8); count(V, F, x0, y0, d, nx, ny, C, e, np.zeros(0), np.zeros(1, np.int64)); st = np.r_[0, np.cumsum(C)[:-1]].astype(np.int64); m = int(C.sum()); H, Z = np.zeros(m, np.int8), np.zeros(m); C[:] = 0; count(V, F, x0, y0, d, nx, ny, C, H, Z, st); G = np.zeros(tuple(N), np.float32); bad = cover(C, H, Z, st, nx, ny, ss, lo[2], h, G); return G, lo, bad
def seat(A, spots=((-62., -17., 168., 15.), (62., -17., 170., 15.)), over=1.1):
    """Swell each shoulder a little so the grips rest on muscle: lift the skin under the grip until it just enters the clearance cut."""
    for x, y, zc, r in spots:
        d = np.hypot(A[:, 0]-x, A[:, 1]-y); k = (d < r*2.2) & (np.abs(A[:, 2]-zc) < 26); e = fit.swept(A[k]); g = e[d[k] < r*.7].min(); lift = np.clip(g-fit.CFG["clearance"]+over, 0, 7); w = np.exp(-(d[k]/r)**2)*np.clip((A[k, 2]-(zc-26))/26, 0, 1); A[k, 2] += lift*w; print("shoulder", x, "gap", g.round(2), "raised", round(float(lift), 2), "mm")
    return A
def run(W, h=.45, faces=900000, out="atlas.stl"):
    t0 = time.time(); z = np.load(W/"posed.npz"); L = lambda n: pickle.load(open(W/n, "rb")); cl = L("cloth.pkl"); cl["cloak"] = (plinth.clear_niche(cl["cloak"][0]), cl["cloak"][1]); T_ = lambda p: trimesh.Trimesh(*p, process=False); A = seat(np.array(z["A"])); parts = [(A, body.tris(z["Q"]))]+list(L("hair.pkl"))+list(cl.values()); parts += [(m.vertices, m.faces) for m in list(plinth.make().values())+plinth.pegs(T_(cl["cloak"]))]
    fix = []
    for v, f in parts:
        m = trimesh.Trimesh(v, f, process=False)
        if not m.is_watertight: print("open part", len(f), "faces")
        fix.append((v, np.asarray(f)[:, ::-1] if m.volume < 0 else f))
    G, lo, bad = voxels(fix, h); print("grid", G.shape, "unbalanced columns", bad, round(time.time()-t0), "s", flush=True)
    solid = G > .5   # close slits thinner than about 1.4 mm between cloth and skin, and fill sealed voids
    r = nd.generate_binary_structure(3, 1); k0 = int((30-lo[2])/h); c = nd.binary_dilation(solid[:, :, k0:], r, iterations=3); c = nd.binary_erosion(c, r, iterations=3, border_value=1); add = c & ~solid[:, :, k0:]
    near = np.zeros(add.shape, bool); q = np.concatenate([cl[n][0] for n in cl]); q = ((q-lo)/h).astype(int); q[:, 2] -= k0; q = q[(q[:, 2] >= 0) & (q[:, 2] < near.shape[2])]; near[tuple(q.T)] = True; near = nd.binary_dilation(near, r, iterations=4); fg = pickle.load(open(W/"fig.pkl", "rb")); hd = np.flatnonzero((fg["V"][:, 2] > 6.6*fg["k"]) & (np.abs(fg["V"][:, 0]) < .12*fg["k"])); tip = z["A"][hd[fg["V"][hd, 1].argmin()]]; ix = np.argwhere(add); far = np.linalg.norm(ix*h+lo+[0, 0, k0*h]-tip, axis=1) < 7; near[tuple(ix[far].T)] = True; print("nose tip", tip.round(1)); add &= near; G[:, :, k0:][add] = 1.; print("slit filled", round(add.sum()*h**3/1000, 1), "cm3"); lab = nd.label(~(G > .5), r)[0]; void = (lab > 0) & (lab != lab[0, 0, 0]); print("sealed voids filled", round(void.sum()*h**3/1000, 2), "cm3"); G[void] = 1.; del lab, void, c, add, near, solid
    g = lambda i: lo[i]+(np.arange(G.shape[i])+.5)*h; X, Y, Z = g(0), g(1), g(2); clr = fit.CFG["clearance"]; j = Z > 150; zz = Z[j]; k = np.flatnonzero(j)
    for i in range(0, len(X), 24):
        q = np.stack(np.meshgrid(X[i:i+24], Y, zz, indexing="ij"), -1); e = fit.swept(q.reshape(-1, 3)).reshape(q.shape[:3]); s = G[i:i+24][:, :, k[0]:]; np.minimum(s, np.clip(.5+(e-clr-.06)/h, 0, 1), out=s)
    G = nd.gaussian_filter(G, .85, output=np.float32)
    v, f, _, _ = marching_cubes(G, .5); del G; v = v*h+lo+h*.5; m = trimesh.Trimesh(v, f[:, ::-1], process=False)
    if m.volume < 0: m.invert()
    lab = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces)); n = np.bincount(lab); print("pieces", len(n), "largest", n.max(), "others", sorted(n)[-6:-1], flush=True); m.update_faces(lab == n.argmax()); m.remove_unreferenced_vertices()
    # Taubin smoothing takes out the voxel steps without shrinking
    import scipy.sparse as sp
    v, e = np.array(m.vertices), m.edges_unique; K = sp.coo_matrix((np.ones(len(e)*2, np.float32), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(v),)*2).tocsr(); K = sp.diags(1/np.maximum(np.asarray(K.sum(1)).ravel(), 1).astype(np.float32))@K
    for _ in range(8): v = v+.5*(K@v-v); v = v-.53*(K@v-v)
    del K; m.vertices = v
    v0, f0 = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32); M = None
    for agg in (3, 2, 1, 0):
        v, f = fs.simplify(v0, f0, target_count=faces, agg=agg); q = plinth.m3.Manifold(plinth.m3.Mesh(np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.uint32))); print("decimate agg", agg, len(f), q.status(), flush=True)
        if q.status() == plinth.m3.Error.NoError and not q.is_empty(): M = q; break
    M = M.trim_by_plane([0., 0., 1.], 0.); m = plinth.T(M); m.merge_vertices(); m.export(W/out); print("saved", len(m.faces), "closed", m.is_watertight, "winding", m.is_winding_consistent, m.bounds.round(1).tolist(), "cm3", round(m.volume/1000, 1), round(time.time()-t0), "s"); return m
if __name__ == "__main__": run(pathlib.Path(sys.argv[1]), h=float(sys.argv[2]) if len(sys.argv) > 2 else .45, out=sys.argv[3] if len(sys.argv) > 3 else "atlas.stl")
