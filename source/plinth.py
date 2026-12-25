"""Oval plinth as one clean lathe profile, rock under the knee, name panel, and the cable parts. All closed solids in mm."""
import numpy as np, trimesh, manifold3d as m3
from fit import CFG
a, b, H = CFG["base"][0]/2, CFG["base"][1]/2, CFG["base"][2]; cy = CFG["base_centre_y"]
def profile():
    """(inset, z) from the bed up: square foot, torus, fillet, scotia, upper torus. No undercut steeper than 45 degrees."""
    arc = lambda r, z, R, t0, t1, n=14: [(r-R*np.cos(np.radians(t)), z+R*np.sin(np.radians(t))) for t in np.linspace(t0, t1, n)]
    p = [(0.6, -2), (0.6, 0), (0, .6), (0, 4.6)]+arc(3.0, 7.0, 2.4, -60, 90)[2:]+[(3.4, 9.4), (3.6, 9.8)]; p += [(3.6+1.5*np.sin(np.pi*t), 9.8+3.6*t) for t in np.linspace(.08, .92, 12)]; p += [(3.6, 13.5), (3.2, 13.9)]+arc(3.4, 15.6, 1.9, -50, 75, 12)+[(4.6, 17.7), (6.0, H)]; return np.array(p)
def lathe(p, n=360):
    t = np.linspace(0, 2*np.pi, n, endpoint=False); V = np.concatenate([np.stack([(a-i)*np.cos(t), cy+(b-i)*np.sin(t), 0*t+z], 1) for i, z in p]); m = len(p); q = np.arange(m*n).reshape(m, n); A, B, C, D = q[:-1], np.roll(q, -1, 1)[:-1], np.roll(q, -1, 1)[1:], q[1:]; F = np.r_[np.stack([A, B, C], -1).reshape(-1, 3), np.stack([A, C, D], -1).reshape(-1, 3)]; V = np.r_[V, [[0, cy, p[0][1]], [0, cy, p[-1][1]]]]; r = np.arange(n); s = np.roll(r, -1); F = np.r_[F, np.c_[s, r, 0*r+m*n], np.c_[(m-1)*n+r, (m-1)*n+s, 0*r+m*n+1]]; return trimesh.Trimesh(V, F, process=False)
M = lambda t: m3.Manifold(m3.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))
def T(m): g = m.to_mesh(); return trimesh.Trimesh(np.asarray(g.vert_properties)[:, :3], np.asarray(g.tri_verts), process=False)
def box(x0, x1, y0, y1, z0, z1): return m3.Manifold.cube([x1-x0, y1-y0, z1-z0]).translate([x0, y0, z0])
def capsule(p, q, r): p, q = np.array(p, float), np.array(q, float); s = m3.Manifold.sphere(r, 40); return m3.Manifold.batch_hull([s.translate(p.tolist()), s.translate(q.tolist())])
def rock(c=(-24, -17), rx=25, ry=21, top=32, seed=3):
    """Low weathered stone under the kneeling knee: a few big soft facets with a little roughness, flared into the plinth."""
    rng = np.random.default_rng(seed); m = trimesh.creation.icosphere(subdivisions=6); v = np.array(m.vertices); d = rng.normal(size=(15, 3)); d[:, 2] = np.abs(d[:, 2])*.9+.1; d /= np.linalg.norm(d, axis=1)[:, None]; k = v@d.T; r = np.where(k > .08, rng.uniform(.74, .93, 15)/np.maximum(k, .08), 9.); r = -np.log(np.exp(-9*np.minimum(r, 3)).sum(1)+np.exp(-9.))/9
    for q in range(3): w = rng.normal(size=(7, 3))*(3.5+3*q); r += .022/(q+1)*np.sin(v@w.T+rng.uniform(0, 6, 7)).sum(1)/1.6
    p = v*r[:, None]*[rx, ry, top-15]; f = np.clip((5-p[:, 2])/9, 0, 1)**2; p[:, :2] *= 1+.16*f[:, None]; m.vertices = p+[c[0], c[1], 15]; return m
def cable():
    """Desk level cleat: a round-ended niche with a softened rim and two 9 mm posts with filleted roots. The cable goes round them in a figure eight, so a tug from the desk stops about 10 mm up. Up to 5 mm cable."""
    y1 = cy+b; r, gap = 4.5, 5.3; w = r+gap; yc = y1-22; fl = 5.; e = 2.6
    def slot(q, z): c = m3.Manifold.cylinder(.02, w+q, w+q, 72); return m3.Manifold.batch_hull([c.translate([0, yc, z]), c.translate([0, y1+14, z])])
    st = [(-1.6, fl), (-.7, fl+.45), (-.2, fl+1.1), (0., fl+2.), (0., H-e)]+[(e*(1-np.cos(np.radians(t))), H-e+e*np.sin(np.radians(t))) for t in (20, 40, 60, 75, 90)]+[(e+.8, H+6)]; g = m3.Manifold()
    for p, q in zip(st[:-1], st[1:]): g = g+m3.Manifold.batch_hull([slot(*p), slot(*q)])
    for s0 in np.linspace(0, 1, 7)[:-1]:   # the mouth opens with a soft flare
        s1 = s0+1/6; W = lambda s: w+5*s*s; Y = lambda s: y1-6.5+7.5*s; g = g+m3.Manifold.batch_hull([box(-W(s0), W(s0), Y(s0), Y(s0)+.02, fl+1.2, H+6), box(-W(s1), W(s1), Y(s1), Y(s1)+.02, fl+1.2, H+6)])
    f = [(r+2.6, fl-.4), (r+2.4, fl+.1), (r+1.2, fl+.7), (r+.45, fl+1.5), (r, fl+2.7), (r, H-1.1), (r-.35, H-.45), (r-1.1, H-.1)]; post = m3.Manifold()
    for (a0, z0), (a1, z1) in zip(f[:-1], f[1:]): post = post+m3.Manifold.cylinder(z1-z0+.01, a0, a1, 72).translate([0, 0, z0])
    return g, [post.translate([0, y1-7.8, 0]), post.translate([0, yc, 0])]
def pegs(cloak, zs=(152., 84.), x0=0.):
    """Pairs of rigid staggered pegs on the cloak: they lean up and out 50 degrees, the cable passes right of one and left of the other."""
    out = []; s = np.asarray(cloak.vertices)
    for z in zs:
        for sx, dz in ((-1, 5.), (1, -5.)): p = np.array([x0+sx*4.1, 0, z+dz]); k = s[(np.hypot(s[:, 0]-p[0], s[:, 2]-p[2]) < 2.5)]; p[1] = k[:, 1].max(); d = np.array([0, np.cos(np.radians(50)), np.sin(np.radians(50))]); out.append(T(m3.Manifold.batch_hull([m3.Manifold.sphere(4.2, 40).translate((p-d*3).tolist()), m3.Manifold.sphere(2.2, 40).translate((p+d*5).tolist())])+capsule(p+d*5, p+d*8, 2.4)))
    return out
def clear_niche(v, back=54.5, half=15., soft=12., z0=30., z1=74.):
    """Slide the foot of the cloak forward, whole columns at a time, so its hem stands on solid plinth behind the cable niche."""
    from scipy.ndimage import maximum_filter, gaussian_filter
    v = np.array(v, float); s = 1.; i = np.floor((v[:, 0]+60)/s).astype(int); j = np.floor((v[:, 2]-5)/s).astype(int); k = (i >= 0) & (i < 120) & (j >= 0) & (j < 90); E = np.full((120, 90), -99.); np.maximum.at(E, (i[k], j[k]), v[k, 1]); D = gaussian_filter(maximum_filter(np.maximum(E-back, 0), 7), 2.5)
    x = (np.arange(120)+.5)*s-60; z = (np.arange(90)+.5)*s+5; f = lambda q: np.clip(q, 0, 1)**2*(3-2*np.clip(q, 0, 1)); D *= f((half+soft-np.abs(x))/soft)[:, None]*f((z1-z)/(z1-z0))[None]
    from scipy.ndimage import map_coordinates
    d = map_coordinates(D, [(v[:, 0]+60)/s-.5, (v[:, 2]-5)/s-.5], order=1, mode="nearest"); v[:, 1] -= d; print("cloak foot moved up to", round(float(d.max()), 1), "mm"); return v
def make():
    base = M(lathe(profile())); w, h, d = CFG.get("name_panel", [40, 8, 1.2]) if isinstance(CFG.get("name_panel"), list) else (40, 8, 1.2); yf = cy-b; zc = 9.2; tab = m3.Manifold.batch_hull([box(-w/2-1.5, w/2+1.5, yf-.4, yf+14, zc-h/2-1.2, zc+h/2+1.2), box(-w/2-1.5, w/2+1.5, yf+4, yf+14, max(zc-h/2-5, .4), zc+h/2+3)]); panel = box(-w/2, w/2, yf-3, yf+.4, zc-h/2, zc+h/2)
    y1 = cy+b; plain = M(lathe(np.array([(.6, -2), (.6, 0), (0, .6), (0, H-1.8), (.25, H-1.0), (.8, H-.35), (1.6, H)])))^box(-21.5, 21.5, y1-24, y1+5, -3, H+3)   # plain piers beside the niche: the moulding stops cleanly against them
    out = base+(tab-panel)+plain; g, posts = cable(); out = out-g
    for p in posts: out = out+p
    return {"plinth": T(out), "rock": rock()}
if __name__ == "__main__":
    import sys, pickle, pathlib
    r = make(); pickle.dump({k: (np.asarray(m.vertices), np.asarray(m.faces)) for k, m in r.items()}, open(pathlib.Path(sys.argv[1])/"plinth.pkl", "wb"))
    for k, m in r.items(): print(k, len(m.faces), m.is_watertight, m.bounds.round(1).tolist(), "cm3", round(m.volume/1000, 1))
