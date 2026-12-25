"""Hair and beard of the Farnese Atlas: thick fluted S-shaped locks that hook at the tip and overlap like roof tiles.
Built on the upright rest head in mm; later turned with the head bone. az 0 = face, 90 = his left ear, 180 = back; el = elevation, degrees."""
import numpy as np, trimesh
from scipy import ndimage as nd
from scipy.spatial import cKDTree
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def ss(x): t = np.clip(x, 0, 1); return t*t*(3-2*t)
def ang(d): return np.degrees(np.arctan2(d[..., 0], -d[..., 1])), np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
def vec(az, el): a, e = np.radians(az), np.radians(el); return np.stack([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)], -1)
class Scalp:
    """Star-shaped height map of the smoothed head plus a volume offset(az, el) in mm."""
    def __init__(s, mesh, centre, offset, sigma=5.):
        s.c = np.asarray(centre, float); s.az = np.arange(-180, 180, 2.); s.el = np.arange(-90, 91, 2.); A, E = np.meshgrid(s.az, s.el); D = vec(A, E).reshape(-1, 3)
        r = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh); l, ri, _ = r.intersects_location(np.tile(s.c, (len(D), 1)), D, multiple_hits=True); q = np.linalg.norm(l-s.c, axis=1); k = q < 34; d = np.zeros(len(D)); np.maximum.at(d, ri[k], q[k]); R = d.reshape(A.shape)
        if (R == 0).any(): R = R[tuple(nd.distance_transform_edt(R == 0, return_distances=False, return_indices=True))]
        w = np.cos(np.radians(E)).clip(.05); f = lambda X: nd.gaussian_filter(X, sigma/2, mode=("nearest", "wrap")); s.R = f(R*w)/f(w); s.H = s.R+f(offset(A, E)); s.A, s.E = A, E
    def at(s, d, H=None): az, el = ang(d); return nd.map_coordinates(s.H if H is None else H, [(el+90)/2, ((az+180)/2) % 180], order=1, mode="grid-wrap")
    def point(s, d): return s.c+d*s.at(d)[..., None]
    def normal(s, d):
        t = unit(np.cross(d, np.array([.13, .21, .97]))); b = np.cross(d, t); e = .06; p = lambda q: s.point(unit(q)); n = unit(np.cross(p(d+e*t)-p(d-e*t), p(d+e*b)-p(d-e*b))); return n*np.sign((n*d).sum(-1, keepdims=True))
    def solid(s, H): m = trimesh.creation.icosphere(subdivisions=5); m.vertices = s.c+m.vertices*s.at(np.asarray(m.vertices), H)[:, None]; return m
def scatter(inside, spacing, n=60000, seed=5):
    """Even points on the region inside(az, el); spacing in mm on a 17 mm head."""
    rng = np.random.default_rng(seed); d = unit(rng.normal(size=(n, 3))); d = d[inside(*ang(d))]; keep = []; t = cKDTree(d); dead = np.zeros(len(d), bool)
    for i in range(len(d)):
        if not dead[i]: keep.append(i); dead[t.query_ball_point(d[i], spacing/17.)] = True
    p = d[keep]
    for _ in range(12): k = cKDTree(p).query(d)[1]; p = unit(np.stack([np.bincount(k, d[:, j], len(p))/np.maximum(np.bincount(k, minlength=len(p)), 1) for j in range(3)], 1))
    return p
def locks(sc, d0, h0, L, w, hand, thick=.74, rise=(.6, 2.6), first=-.55, total=2.7, groove=.52, nu=24, nv=18):
    """Sweep one fluted lock per root direction d0 with heading h0; hand = +1 or -1 sets the side it curls to."""
    n = len(d0); L, w, hand, first, total = [np.broadcast_to(np.asarray(x, float), (n,)).copy() for x in (L, w, hand, first, total)]; d = d0.copy(); P = sc.point(d); N = sc.normal(d); h = unit(h0-N*(h0*N).sum(1, keepdims=True)); C, T, NN = [], [], []; u = np.linspace(0, 1, nu)
    turn = lambda x: first*ss(x/.4) if x < .4 else first+(total-first)*((x-.4)/.6)**1.35
    for j in range(nu):
        C.append(P+N*(rise[0]+(rise[1]-rise[0])*ss(u[j]*1.25))); T.append(h); NN.append(N)
        if j == nu-1: break
        a = hand*(turn(u[j+1])-turn(u[j])); h = unit(h*np.cos(a)[:, None]+np.cross(N, h)*np.sin(a)[:, None]); d = unit(P+h*(L/(nu-1))[:, None]-sc.c); Q = sc.point(d); N = sc.normal(d); h = unit(Q-P); h = unit(h-N*(h*N).sum(1, keepdims=True)); P = Q
    C, T, NN = [np.array(x) for x in (C, T, NN)]; B = np.cross(T, NN); wid = np.interp(u, [0, .12, .42, .75, .93, 1], [.40, .74, 1., .72, .34, .08]); th = np.interp(u, [0, .15, .5, .85, 1], [.55, .8, 1., .85, .3]); ph = np.linspace(0, 2*np.pi, nv, endpoint=False); x, y = np.cos(ph), np.sin(ph)
    fl = 1-groove*np.exp(-(np.abs(x-.12)/.24)**1.5)*np.clip(y*3+.2, 0, 1); X = (x*wid[:, None])[:, None]*(w/2)[None, :, None]; Y = (y*fl*th[:, None])[:, None]*(w/2*thick*1.25)[None, :, None]; V = (C[:, :, None]+B[:, :, None]*X[..., None]+NN[:, :, None]*Y[..., None]).transpose(1, 0, 2, 3)
    a = np.arange(nu*nv).reshape(nu, nv); q = np.stack([a[:-1], a[1:], np.roll(a, -1, 1)[1:], np.roll(a, -1, 1)[:-1]], -1).reshape(-1, 4); cap = lambda c, r, s: np.stack([np.full(nv, c), r, np.roll(r, -1)][::1] if s else [np.full(nv, c), np.roll(r, -1), r], 1); f = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]], cap(nu*nv, a[0], 1), cap(nu*nv+1, a[-1], 0)]
    vs = np.concatenate([V.reshape(n, -1, 3), (C[0]-T[0]*.6)[:, None], (C[-1]+T[-1]*(w*.12)[:, None])[:, None]], 1); m = trimesh.Trimesh(vs.reshape(-1, 3), (f[None]+(np.arange(n)*(nu*nv+2))[:, None, None]).reshape(-1, 3), process=False)
    if m.volume < 0: m.invert()
    return m
hairline = lambda az: np.interp(np.abs(az), [0, 20, 42, 58, 72, 88, 112, 135, 180], [50, 48, 41, 29, 12, -4, -18, -30, -36])
cheek = lambda az: np.interp(np.abs(az), [0, 9, 16, 26, 42, 58, 74, 90], [-41, -41, -38, -29, -17, -6, 3, -2])
def build(mesh, centre, seed=4, chest=None):
    """Returns the scalp and the closed parts: volume under the locks, hair locks, beard locks, moustache."""
    rng = np.random.default_rng(seed); R = lambda a, b, n: rng.uniform(a, b, n)
    def off(A, E): chin = np.exp(-(A/36)**2-((E+62)/22)**2); return ss((E-hairline(A)+5)/9)*2.0+ss((cheek(A)+2.5-E)/5)*ss((E+86)/10)*ss((98-np.abs(A))/14)*(1.8+6.0*chin)
    sc = Scalp(mesh, centre, off); A, E = sc.A, sc.E
    if chest is not None:   # chest = (torso mesh in head axes, aim point): let the beard grow until it rests on the chest
        D = vec(A, E); aim = unit(chest[1]-sc.c); th = np.degrees(np.arccos(np.clip(D@aim, -1, 1))); w = np.exp(-(th/18)**2)*ss((cheek(A)-6-E)/14); l, ri, _ = trimesh.ray.ray_pyembree.RayMeshIntersector(chest[0]).intersects_location(np.tile(sc.c, (D[..., 0].size, 1)), D.reshape(-1, 3), multiple_hits=False); q = np.full(D[..., 0].size, np.nan); q[ri] = np.linalg.norm(l-sc.c, axis=1); q = q.reshape(A.shape); q = np.where(np.isfinite(q), q, np.nanmax(q)); goal = np.clip(q+1.5-sc.H, 0, 17); sc.H = sc.H+nd.gaussian_filter(goal*w, 2.); print("beard grows up to", (goal*w).max().round(1), "mm towards the chest")
    region = np.maximum(ss((E-hairline(A)+3)/5), ss((cheek(A)+2-E)/3)*ss((E+84)/8)*ss((97-np.abs(A))/9)); parts = [sc.solid(sc.H-.3-(1-region)*5.5)]
    crown = vec(np.array(176.), np.array(62.)); p = scatter(lambda a, e: e > hairline(a)+5, 3.35, seed=seed); top = scatter(lambda a, e: vec(a, e)@crown > .74, 3.0, seed=seed+7); p = np.r_[p, top]; n = len(p); flow = unit(p*(p@crown)[:, None]-crown); swirl = np.cross(p, flow); az, el = ang(p); hd = np.sign(az+rng.normal(size=n)*14)*np.where(rng.random(n) < .22, -1, 1); front = np.exp(-(az/50)**2)*ss((el-38)/14)
    parts.append(locks(sc, p, unit(flow+swirl*(rng.normal(size=n)*.22-.35*hd)[:, None]), R(11.5, 15, n)*(1-.12*front), R(4.6, 5.7, n), hd, rise=(.4, 2.5), first=-R(.4, .8, n), total=R(2.3, 3.2, n)))
    p = scatter(lambda a, e: (e < cheek(a)-1) & (e > -80) & (np.abs(a) < 94), 2.75, seed=seed+1); n = len(p); z1 = np.clip(sc.at(p)/19.5, 1, 1.25); az, el = ang(p); g = np.array([0, -.12, -1.]); down = unit(g-p*(p@g)[:, None]); s = np.where(np.abs(az) < 4, np.where(rng.random(n) < .5, 1, -1), np.sign(az)); out = unit(np.cross(p, down)); out *= np.sign(out[:, 0]*s+1e-9)[:, None]; hd = s*np.where(rng.random(n) < .25, -1, 1)
    q = scatter(lambda a, e: (e < cheek(a)+2.5) & (e > -80) & (np.abs(a) < 42), 2.35, seed=seed+9); m = len(q); z2 = np.clip(sc.at(q)/19.5, 1, 1.25); az2, _ = ang(q); dn = unit(g-q*(q@g)[:, None]); s2 = np.where(rng.random(m) < .5, 1, -1); parts.append(locks(sc, q, unit(dn+np.array([1., 0, 0])*(np.sign(az2)*.12+rng.normal(size=m)*.22)[:, None]), R(9.5, 13, m)*z2, R(3.9, 4.8, m)*z2, s2, rise=(.5, 2.7), first=-R(.4, .8, m), total=R(2.4, 3.4, m)))
    parts.append(locks(sc, p, unit(down+out*(.30+.25*np.exp(-(az/25)**2)+rng.normal(size=n)*.2)[:, None]), R(8.5, 11.5, n)*z1, R(3.7, 4.6, n)*z1, hd, rise=(.3, 2.2), first=-R(.3, .7, n), total=R(2.6, 3.7, n)))
    # moustache: two broad locks from under the nose, over the corners of the mouth, into the beard
    a, e = np.array([-2.5, 2.5, -7., 7., -13., 13.]), np.array([-29., -29., -31., -31., -34., -34.]); p = vec(a, e); h = unit(np.stack([np.sign(a)*1., 0*a, -.55+0*a], 1)); parts.append(locks(sc, p, h, [15., 15., 14., 14., 12., 12.], [4.2, 4.2, 4.0, 4.0, 3.9, 3.9], np.sign(a), rise=(.5, 2.0), first=.45, total=-1.1))
    return sc, parts
def eyes(fig):
    """Blank marble eyeballs, fitted to MakeHuman's own eye vertices."""
    v = fig.V[14598:14742]; out = []
    for s in (-1, 1): q = v[v[:, 0]*s > 0]; c = (q.min(0)+q.max(0))/2; m = trimesh.creation.icosphere(subdivisions=3, radius=(np.ptp(q[:, 0])/2)*1.0); m.apply_translation(c); out.append(m)
    return trimesh.util.concatenate(out)
def make(fig, A=None, Q=None):
    """Everything for the head in the pose: closed meshes, already turned with the head bone."""
    import body
    k = fig.c["mm_per_unit"]; V, F = fig.V[:fig.n], fig.F
    for _ in range(2): V, F, _ = body.subdivide(V, F)
    T = body.tris(F); z = V[T].mean(1); m = trimesh.Trimesh(V, T[(z[:, 2] > 5.9*k) & (abs(z[:, 0]) < 1.6*k)], process=False); m.remove_unreferenced_vertices(); G, H0, P0 = fig.G["head"], fig.H["head"], fig.P["head"]; chest = None
    if A is not None:
        to = lambda x: (x-P0)@G+H0; tt = body.tris(Q); tq = V[tt].mean(1); tm = trimesh.Trimesh(to(A), tt[tq[:, 2] < 5.75*k], process=False); tm.remove_unreferenced_vertices(); chest = (tm, to(np.array([[-8., -25., 153.]]))[0])
    sc, parts = build(m, H0+np.array([0, -.12, .30])*k, chest=chest); parts = [eyes(fig)]+parts
    for p in parts: p.vertices = (np.asarray(p.vertices)-fig.H["head"])@fig.G["head"].T+fig.P["head"]
    if A is not None:   # sloped web behind the beard: carries it down to the chest, hidden from the front
        q = np.asarray(parts[1].vertices); lab = np.asarray(tm.vertices); tw = (lab-H0)@G.T+P0; low = q[(q[:, 2] < q[:, 2].min()+9) & (np.abs(q[:, 0]+9) < 8)]; b = low.mean(0)+[0, 3, 4]; ct = tw[cKDTree(tw).query(b+[0, 6, -9])[1]]; s = [trimesh.creation.icosphere(subdivisions=3, radius=r) for r in (6.5, 5.)]; s[0].apply_translation(b); s[1].apply_translation(ct+[0, 2, 0]); parts.append(trimesh.util.concatenate(s).convex_hull); print("beard web from", b.round(0), "to chest", ct.round(0))
    return parts
