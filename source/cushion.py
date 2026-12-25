"""v2c -> v2e: a folded cushion of cloak behind the head, under the controller. Arms unchanged. Everything stays out of the lift path.
usage: pads.py in.stl out.stl"""
import sys, pathlib; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, trimesh, fit, manifold3d as m3, fast_simplification as fs
from scipy import ndimage as nd
from skimage.measure import marching_cubes
h = .4; CLR = fit.CFG["clearance"]; FZ = 202.   # FZ mm: height of the front stop
def M(m): q = m3.Manifold(m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))); assert q.status() == m3.Error.NoError, q.status(); return q
def smin(a, b, k): t = np.clip(.5+.5*(b-a)/k, 0, 1); return b*(1-t)+a*t-k*t*(1-t)
def smax(a, b, k): return -smin(-a, -b, k)
def cap(p, a, b, r0, r1): a, b = np.array(a, float), np.array(b, float); d = b-a; t = np.clip(((p-a)@d)/(d@d), 0, 1); return np.linalg.norm(p-a-t[..., None]*d, axis=-1)-(r0+(r1-r0)*t)
def solid_sd(A, X, Y, Z):
    g = np.stack(np.meshgrid(X, Y, indexing="ij"), -1).reshape(-1, 2); o = np.c_[g+1.3e-4, np.full(len(g), Z[0]-200)]; loc, r, tri = A.ray.intersects_location(o, np.tile([0, 0, 1.], (len(o), 1)), multiple_hits=True); up = np.where(A.face_normals[tri][:, 2] < 0, 1, -1)
    c = np.zeros((len(g), len(Z)+1), np.int32); np.add.at(c, (r, np.clip(np.ceil((loc[:, 2]-Z[0])/h).astype(int), 0, len(Z))), up); s = (np.cumsum(c, 1)[:, :-1] > 0).reshape(len(X), len(Y), len(Z)); return nd.gaussian_filter((nd.distance_transform_edt(~s)-nd.distance_transform_edt(s))*h, .8)
def cushion(A):
    """Folded cloak behind the head: carries the controller's underside from front corner to well behind its balance point, and stops it in front, against the nape."""
    X = np.arange(-46, 46, h); Y = np.arange(-40, 44, h); Z = np.arange(160, 226, h); sa = solid_sd(A, X, Y, Z); P = np.stack(np.meshgrid(X, Y, Z, indexing="ij"), -1); e = np.empty(P.shape[:3])
    for i in range(len(X)): e[i] = fit.swept(P[i].reshape(-1, 3)).reshape(P.shape[1:3])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; a = np.arctan2(z-184, y-4); tw = a+x*.022+.25*np.sin(x*.11)
    fold = 1.5*np.cos(tw*5)+.7*np.cos(tw*11+1.3); tap = .011*np.maximum(np.abs(x-1)-9, 0)**2                 # a loosely twisted roll that thins out towards both shoulders
    mid = cap(P, [-27, 1, 185], [27, 1, 185], 12, 12)+tap*.5; back = cap(P, [-24, 18, 194.5], [24, 18, 194.5], 9, 9)+tap; under = cap(P, [-17, 19, 181], [17, 19, 181], 9, 9)+1.8*tap; low = cap(P, [-14, 21, 168], [14, 21, 168], 5, 5)+2.5*tap
    front = cap(P, [-9, -27.5, FZ-.5], [11, -27.5, FZ], 5.2, 5.4)+.03*np.maximum(np.abs(x-1)-8, 0)**2; neck = cap(P, [-13, -20, 188], [13, -20, 188], 7, 7); nape = cap(P, [-10, -25, 195], [12, -25, 195], 6.5, 6.5)
    curl = .45*np.cos(tw*4+z*.35)                                                                              # the stop is the collar of the cloak, tucked under the back of his hair
    body = smin(smin(smin(smin(mid, back, 9.), under, 9.), low, 8.)+fold*np.clip((14-np.abs(e-3))/14+.4, 0, 1), smin(smin(front, nape, 5.), neck, 6.)+curl, 6.); f = smin(body, sa+.25, 2.5+5.*np.clip((y+6)/14, 0, 1))
    f = np.where(e < 60, smax(f, CLR+.05-e, .3), f)
    d = nd.distance_transform_edt(f < 0)*h; f = np.maximum(f, nd.distance_transform_edt(d < .95)*h-1.15); f = nd.gaussian_filter(f, .7)
    far = np.minimum(np.minimum(X-X[0], X[-1]-X)[:, None, None], np.minimum(Y-Y[0], Y[-1]-Y)[None, :, None]); far = np.minimum(far, np.minimum(Z-Z[0], Z[-1]-Z)[None, None]); f = np.maximum(f, 1.5-far); f = np.maximum(f, np.where(body > 9, .5, -99))
    v, t, _, _ = marching_cubes(f.astype(np.float32), 0.); v = v*h+[X[0], Y[0], Z[0]]; m = trimesh.Trimesh(v, t[:, ::-1])
    if m.volume < 0: m.invert()
    v, t = fs.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32), target_reduction=.72); return trimesh.Trimesh(v, t)
if __name__ == "__main__":
    A = trimesh.load(sys.argv[1]); q = M(A); v0 = A.volume
    q = q+M(cushion(A))
    parts = sorted(q.decompose(), key=lambda p: -p.volume()); print("bodies", len(parts), [round(p.volume(), 2) for p in parts[1:6]]); g = parts[0].to_mesh(); m = trimesh.Trimesh(g.vert_properties[:, :3], g.tri_verts); m.merge_vertices(); 
    print("closed", m.is_watertight, "winding", m.is_winding_consistent, "euler", m.euler_number, "faces", len(m.faces), "added cm3", round((m.volume-v0)/1000, 2)); m.export(sys.argv[2])
