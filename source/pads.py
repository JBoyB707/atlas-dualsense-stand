"""v2c -> v2d: a rolled fold of cloth on each upper arm that cups the end of the grip from below and in front. Everything stays out of the lift path.
usage: pads.py in.stl out.stl"""
import sys, pathlib; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, trimesh, fit, manifold3d as m3, fast_simplification as fs
from scipy import ndimage as nd
from skimage.measure import marching_cubes
h = .4; CLR = fit.CFG["clearance"]; LIP = 189.5; WALL = 4.2; HALF = 13.5   # mm: height of the front lip, cup thickness, half width along the arm
def M(m): q = m3.Manifold(m3.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32))); assert q.status() == m3.Error.NoError, q.status(); return q
def smin(a, b, k): t = np.clip(.5+.5*(b-a)/k, 0, 1); return b*(1-t)+a*t-k*t*(1-t)
def smax(a, b, k): return -smin(-a, -b, k)
def cap(p, a, b, r0, r1): a, b = np.array(a, float), np.array(b, float); d = b-a; t = np.clip(((p-a)@d)/(d@d), 0, 1); return np.linalg.norm(p-a-t[..., None]*d, axis=-1)-(r0+(r1-r0)*t)
def solid_sd(A, X, Y, Z):
    g = np.stack(np.meshgrid(X, Y, indexing="ij"), -1).reshape(-1, 2); o = np.c_[g+1.3e-4, np.full(len(g), Z[0]-200)]; loc, r, tri = A.ray.intersects_location(o, np.tile([0, 0, 1.], (len(o), 1)), multiple_hits=True); up = np.where(A.face_normals[tri][:, 2] < 0, 1, -1)
    c = np.zeros((len(g), len(Z)+1), np.int32); np.add.at(c, (r, np.clip(np.ceil((loc[:, 2]-Z[0])/h).astype(int), 0, len(Z))), up); s = (np.cumsum(c, 1)[:, :-1] > 0).reshape(len(X), len(Y), len(Z)); return nd.gaussian_filter((nd.distance_transform_edt(~s)-nd.distance_transform_edt(s))*h, .8)
def pad(A, side):
    cx = 65.*side; X = np.arange(cx-29, cx+29, h); Y = np.arange(-70, 16, h); Z = np.arange(140, 200, h); sa = solid_sd(A, X, Y, Z); P = np.stack(np.meshgrid(X, Y, Z, indexing="ij"), -1); e = np.empty(P.shape[:3])
    for i in range(len(X)): e[i] = fit.swept(P[i].reshape(-1, 3)).reshape(P.shape[1:3])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; u = (x-cx)*side
    a = np.arctan2(z-162, -(y+14)); w = u+2.2*np.sin(a*1.3+side)                                              # cloth wound round the arm: folds run round it, slightly slanted
    fold = 1.0*np.cos(2*np.pi*(w+.10*(z-170))/8.2)+.5*np.cos(2*np.pi*(w-.12*y)/4.9+1.)
    lip = LIP+1.1*np.sin(u*.33+side)+.5*np.sin(u*.8)-.02*np.maximum(np.abs(u)-6, 0)**2
    inner = u+HALF-1.5; ends = np.maximum(u-HALF, -inner)-1.2*np.sin(z*.22+y*.12)
    rr = np.clip((z-(LIP-9))/9, 0, 1); shell = smax(smax(smax(e-(CLR+WALL+3.0*rr*rr+fold*.75), z-lip, 3.2), ends, 3.5), y+8, 2.)
    roll = cap(P, [cx-side*1, -14, 163], [cx, -39, 170.5], 12., 9.)+fold*.9
    band = smax(sa-2.0-fold*.75, ends-2.5+1.5*np.sin(a*3), 1.6)                                               # the turn round the arm
    band = smax(smax(band, z-(178+2*np.sin(u*.5)), 3.), u-9-1.5*np.sin(a*2.3), 2.)
    roll = smin(roll, band, 3.)
    body = smin(shell, roll, 5.); f = smin(body, sa+.25, 5.)                                                 # .25: hides inside the old skin away from the pad
    r = np.clip((z-(LIP-7.5))/7.5, 0, 1); lead = CLR+.05+3.6*r*r*(y < -20)                                    # funnel: the rim opens outwards and steers the grip in
    f = np.where(e < 60, smax(f, lead-e, .3), f)
    d = nd.distance_transform_edt(f < 0)*h; f = np.maximum(f, nd.distance_transform_edt(d < .95)*h-1.15)       # no edge thinner than about 2 mm
    f = nd.gaussian_filter(f, .7)
    f[[0, -1]] = 1; f[:, [0, -1]] = 1; f[:, :, [0, -1]] = 1
    far = np.minimum(np.minimum(X-X[0], X[-1]-X)[:, None, None], np.minimum(Y-Y[0], Y[-1]-Y)[None, :, None]); far = np.minimum(far, np.minimum(Z-Z[0], Z[-1]-Z)[None, None]); f = np.maximum(f, 1.5-far)
    f = np.maximum(f, np.where(body > 14, .5, -99))                                                          # drop far-away copies of the figure
    v, t, _, _ = marching_cubes(f.astype(np.float32), 0.); v = v*h+[X[0], Y[0], Z[0]]; m = trimesh.Trimesh(v, t[:, ::-1]);
    if m.volume < 0: m.invert()
    v, t = fs.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32), target_reduction=.72); m = trimesh.Trimesh(v, t); print("side", side, "pad closed", m.is_watertight, "faces", len(m.faces)); return m
if __name__ == "__main__":
    A = trimesh.load(sys.argv[1]); q = M(A); v0 = A.volume
    for s in (-1, 1): q = q+M(pad(A, s))
    parts = sorted(q.decompose(), key=lambda p: -p.volume()); print("bodies", len(parts), [round(p.volume(), 2) for p in parts[1:6]]); g = parts[0].to_mesh(); m = trimesh.Trimesh(g.vert_properties[:, :3], g.tri_verts); m.merge_vertices(); 
    print("closed", m.is_watertight, "winding", m.is_winding_consistent, "euler", m.euler_number, "faces", len(m.faces), "added cm3", round((m.volume-v0)/1000, 2)); m.export(sys.argv[2])
