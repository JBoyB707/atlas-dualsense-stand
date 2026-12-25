"""Start shapes for the cloth simulation: colliders, pleated cloak and skirt-like loin cloth. Writes cloth_in.npz (mm)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, pickle, trimesh, fast_simplification as fs, body, fit
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
W = pathlib.Path(sys.argv[1]); z = np.load(W/"posed.npz"); A, Q = z["A"], z["Q"]; F = pickle.load(open(W/"fig.pkl", "rb")); H, P, G, k, V0 = [F[x] for x in ("H", "P", "G", "k", "V")]; hair = pickle.load(open(W/"hair.pkl", "rb")); T = body.tris(Q); pc = lambda t: np.asarray(t, float)
def occupy(V, T, lo, n, h):
    """Winding number > 0 on a grid, from signed crossings of vertical rays: unions overlapping and self-crossing shells."""
    m = trimesh.Trimesh(V, T, process=False); x, y = [lo[i]+h*np.arange(n[i])+1e-4 for i in (0, 1)]; X, Y = np.meshgrid(x, y, indexing="ij"); o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, V[:, 2].min()-5)], 1); l, r, t = m.ray.intersects_location(o, np.tile([0, 0, 1.], (len(o), 1)), multiple_hits=True); s = np.where(m.face_normals[t, 2] < 0, 1, -1); K = np.ceil((l[:, 2]-lo[2])/h).astype(int); a = np.zeros((len(o), n[2]+1), np.int16); np.add.at(a, (r, np.clip(K, 0, n[2])), s); return (np.cumsum(a, 1)[:, :-1] > 0).reshape(n)
# loin cloth: close the gap between the thighs, step 2.6 mm off the skin, cut at waist and hem
lo, h = np.array([-62., -70, 38]), 1.; n = np.array([160, 160, 100]); occ = occupy(A, T, lo, n, h); d = nd.distance_transform_edt(~occ); big = d <= 15; e = nd.distance_transform_edt(big); f = nd.gaussian_filter(e-(15-2.8), 1.3); sv, sf, _, _ = marching_cubes(np.pad(f, 1, constant_values=-5), 0.); sv = (sv-1)*h+lo
i = cKDTree(A).query(sv)[1]; rest = V0[i]/k; pel = (sv-P["root"])@G["root"]+H["root"]; waist = 2.35*k-pel[:, 2]; t = np.full(len(sv), -1.)
for s in "LR": a, b = H[f"upperleg01.{s}"], H[f"lowerleg01.{s}"]; q = ((V0[i]-a)@(b-a))/((b-a)@(b-a)); side = (V0[i][:, 0] > 0) == (s == "L"); t = np.where(side, q, t)
hem = (.40-t)*60; m = trimesh.Trimesh(sv, sf, process=False); L = trimesh.graph.edges_to_coo(m.edges_unique).tocsr().astype(float); L = L+L.T; import scipy.sparse as sp; L = sp.diags(1/np.asarray(L.sum(1)).ravel())@L
arm = rest[:, 0].__abs__() > 2.75; hem[arm] = -20
for _ in range(25): hem = .4*hem+.6*(L@hem)
v, g, w1 = body.clip(np.c_[sv, waist, hem], sf, hem); v, g, _ = body.clip(v, g, v[:, 3]); skirt = trimesh.Trimesh(v[:, :3], g, process=False); wv = v[:, 3]
lab = trimesh.graph.connected_component_labels(skirt.face_adjacency, node_count=len(g)); g = g[lab == np.bincount(lab).argmax()]; u, inv = np.unique(g, return_inverse=True); skirt = trimesh.Trimesh(v[u, :3], inv.reshape(-1, 3), process=False); wv = wv[u]; _v = v[u, :3]; dv, df = fs.simplify(_v.astype(np.float32), inv.reshape(-1, 3).astype(np.int32), target_reduction=.62); wv = wv[cKDTree(_v).query(dv)[1]]; u = dv; skirt = trimesh.Trimesh(dv, df, process=False); print("skirt", len(u), skirt.bounds.round(0).tolist())
# cloak: a pleated sheet, v runs from the front hem over the shoulder and down the back
nu, nv = 112, 90; U = np.linspace(0, 1, nu); yz = np.array([[-36, 134], [-35, 158], [-28, 179], [-12, 187.5], [6, 187], [26, 174], [45, 149], [59, 116], [66, 78], [70, 44], [75, 19.5]]); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(yz, axis=0), axis=1))]; s = np.linspace(0, c[-1], nv); path = np.stack([np.interp(s, c, yz[:, j]) for j in (0, 1)], 1); path = nd.gaussian_filter1d(path, 3, axis=0, mode="nearest"); top = c[3]
S, X0 = np.meshgrid(s, U, indexing="ij"); fan = np.clip((S-top)/(c[-1]-top), 0, 1); front = np.clip((top-S)/top, 0, 1); x = -21+66*X0+fan**.9*(-4+22*X0)*1.; x = np.where(S < top, x-front*4, x); y, zz = [np.repeat(path[:, j][:, None], nu, 1) for j in (0, 1)]; lim = 5+81*np.sqrt(np.clip(1-(x/75)**2, .02, 1)); y = np.where(fan > .45, y+(np.minimum(y, lim)-y)*np.clip((fan-.45)/.35, 0, 1), y)
rng = np.random.default_rng(2); ph = 2*np.pi*(X0*11+.35*np.sin(X0*9+1)+.12*np.sin(fan*4+X0*20)); amp = 1.3+3.6*np.clip(fan*2.2, 0, 1)+front*1.2; w = np.sin(ph)*amp; tn = np.gradient(path, axis=0); tn /= np.linalg.norm(tn, axis=1, keepdims=True); y = y+w*-tn[:, 1][:, None]*1.; zz = zz+w*tn[:, 0][:, None]; x = x+.45*amp*np.sin(2*ph)
C = np.stack([x, y, zz], -1).reshape(-1, 3); a = np.arange(nu*nv).reshape(nv, nu); q = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4); keep = ~((S[:-1, :-1] < top-5) & (X0[:-1, :-1] < .74)).ravel(); q = q[keep]; pin = np.exp(-((S-top)/7)**2).ravel(); u, inv = np.unique(q, return_inverse=True); C, pin, q = C[u], pin[u], inv.reshape(-1, 4)
dec = lambda V, T, r: fs.simplify(np.asarray(V, np.float32), np.asarray(T, np.int32), target_reduction=r); bv, bf = dec(A, T, .9); hv, hf = dec(*hair[1], .7); ct = fit.place("ctl.stl"); cv, cf = dec(ct.vertices, ct.faces, max(0, 1-15000/len(ct.faces)))
print("cloak", len(C), "body", len(bf), "ctl", len(cf), "cloak in controller path", (fit.swept(C) < 1).sum()); np.savez(W/"cloth_in.npz", cloak=C, cloakq=q, pin=pin, skirt=skirt.vertices, skirtf=skirt.faces, waist=wv, bv=bv, bf=bf, hv=hv, hf=hf, cv=cv, cf=cf)
