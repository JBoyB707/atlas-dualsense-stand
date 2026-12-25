"""Fast grey sketches with Embree: key light with a soft shadow, sky light with occlusion, compiled joint-bilateral smoothing.
shoot(parts, cams, out, size): parts = [(mesh, rgb)], cams = [dict(eye=direction from the target, at=target, w=width in mm, key=light direction)]"""
import numpy as np, trimesh, time, numba as nb
from PIL import Image
from trimesh.ray.ray_pyembree import RayMeshIntersector
unit = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
STONE = (.80, .775, .72); WHITE = (.93, .935, .95); DARK = (.13, .135, .15)
@nb.njit(cache=True, fastmath=True)
def _corner(F, N, A, st, fl, cosang):
    out = np.zeros((len(F), 3, 3), np.float32)
    for i in range(len(F)):
        for c in range(3):
            v = F[i, c]; x = y = z = 0.
            for j in range(st[v], st[v+1]):
                g = fl[j]
                if N[g, 0]*N[i, 0]+N[g, 1]*N[i, 1]+N[g, 2]*N[i, 2] > cosang: a = A[g]; x += a*N[g, 0]; y += a*N[g, 1]; z += a*N[g, 2]
            l = (x*x+y*y+z*z)**.5+1e-12; out[i, c, 0] = x/l; out[i, c, 1] = y/l; out[i, c, 2] = z/l
    return out
def corner_normals(m, angle=38):
    """Normals per face corner, averaged only over faces within the crease angle, so edges of the plinth stay crisp."""
    F = np.asarray(m.faces); v = F.ravel(); o = np.argsort(v, kind="stable"); st = np.searchsorted(v[o], np.arange(len(m.vertices)+1)); return _corner(F.astype(np.int64), np.asarray(m.face_normals), np.asarray(m.area_faces), st, o//3, np.cos(np.radians(angle)))
@nb.njit(cache=True, fastmath=True)
def _smooth(ao, ks, N, P, ok, r, px):
    h, w = ao.shape; A = ao.copy(); K = ks.copy(); sp = 1/(px*2.5)**2; ga = 1/(r*r*.8); gk = 1/(max(r*.6, 1)**2*.8)
    for y in range(h):
        for x in range(w):
            if not ok[y, x]: continue
            sa = wa = sk = wk = 0.
            for j in range(max(0, y-r), min(h, y+r+1)):
                for i in range(max(0, x-r), min(w, x+r+1)):
                    if not ok[j, i]: continue
                    d = 0.; e = 0.
                    for c in range(3): t = N[j, i, c]-N[y, x, c]; d += t*t; e += (P[j, i, c]-P[y, x, c])*N[y, x, c]
                    q = np.exp(-d*18-e*e*sp); rr = (i-x)**2+(j-y)**2; a = q*np.exp(-rr*ga); k = q*np.exp(-rr*gk); sa += a*ao[j, i]; wa += a; sk += k*ks[j, i]; wk += k
            A[y, x] = sa/wa; K[y, x] = sk/wk
    return A, K
def sheet(ims, cols):
    h, w = ims[0].shape[:2]; rows = -(-len(ims)//cols); s = np.full((h*rows, w*cols, 3), 225, np.uint8)
    for i, im in enumerate(ims): s[i//cols*h:i//cols*h+h, i%cols*w:i%cols*w+w] = im
    return s
def shoot(parts, cams, out=None, size=1000, cols=2, spp=8, key=(-.55, -.75, .95), smooth=5, angle=38, persp=6.0):
    t0 = time.time(); ms = [m for m, _ in parts]; M = trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]; FN = np.asarray(M.face_normals)
    CN = np.concatenate([corner_normals(m, angle) for m in ms]); col = np.concatenate([np.tile(np.array(c, np.float32), (len(m.faces), 1)) if np.ndim(c) == 1 else np.asarray(c, np.float32) for m, c in parts]); R = RayMeshIntersector(M); ims = []; rng = np.random.default_rng(3); V, F = np.asarray(M.vertices), np.asarray(M.faces)
    for c in cams:
        kd = unit(np.array(c.get("key", key), float)); at = np.array(c["at"], float); d = unit(np.array(c["eye"], float)); w = c["w"]; eye = at+d*w*persp; up = np.array(c.get("up", (0, 0, 1)), float); r = unit(np.cross(up, d)); u = np.cross(d, r)
        g = (np.arange(size)+.5)/size-.5; X, Y = np.meshgrid(g*w, -g*w); dirs = unit(at+X[..., None]*r+Y[..., None]*u-eye).reshape(-1, 3); org = np.tile(eye, (size*size, 1)); loc, ri, ti = R.intersects_location(org, dirs, multiple_hits=False); img = np.full((size*size, 3), .885, np.float32); img *= (1.03-.10*(np.arange(size*size)//size/size))[:, None]
        if len(ri):
            tri = V[F[ti]]; e0, e1, e2 = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0], loc-tri[:, 0]; d00, d01, d11, d20, d21 = [(a*b).sum(1) for a, b in ((e0, e0), (e0, e1), (e1, e1), (e2, e0), (e2, e1))]
            den = np.maximum(d00*d11-d01*d01, 1e-18); b1 = (d11*d20-d01*d21)/den; b2 = (d00*d21-d01*d20)/den; B = np.stack([1-b1-b2, b1, b2], 1).astype(np.float32); N = unit((CN[ti]*B[..., None]).sum(1)); gn = FN[ti]; fl = (gn*dirs[ri]).sum(1) > 0; N[fl] *= -1; gn = np.where(fl[:, None], -gn, gn); P0 = loc+gn*(w*2e-4); n = len(ri)
            ks = np.zeros(n, np.float32); ao = np.zeros(n, np.float32); kn = max(2, spp//3)
            for i in range(kn): ld = unit(kd+rng.normal(size=(n, 3))*.09); lit = (N@kd) > 0; h = np.ones(n, bool); h[lit] = R.intersects_any(P0[lit], ld[lit]); ks += ~h
            for i in range(spp): ld = unit(unit(rng.normal(size=(n, 3)))*.99+N); ao += ~R.intersects_any(P0, ld)*(.55+.45*ld[:, 2]).astype(np.float32)
            ks /= kn; ao /= spp
            if smooth:
                f = lambda a: (lambda q: (q.__setitem__(ri, a), q.reshape((size, size)+a.shape[1:]))[1])(np.zeros((size*size,)+a.shape[1:], np.float32)); A, K = _smooth(f(ao), f(ks), f(N.astype(np.float32)), f((loc-at).astype(np.float32)), f(np.ones(n, np.float32)) > 0, smooth, w/size); ao, ks = A.ravel()[ri], K.ravel()[ri]
            hv = unit(kd-dirs[ri]); spec = .10*np.maximum((N*hv).sum(1), 0)**28*ks; rim = np.maximum(N@unit(np.array([-kd[0], .5, .35])), 0)*.12*ao; L = .92*np.maximum(N@kd, 0)*ks+.62*ao+rim+.02; img[ri] = col[ti]*L[:, None]*np.array([1.0, .985, .955])+spec[:, None]
        ims.append((np.clip(img, 0, 1)**(1/1.12)*255).astype(np.uint8).reshape(size, size, 3))
    s = sheet(ims, cols)
    if out: Image.fromarray(s).save(out); print("saved", out, s.shape[1], "x", s.shape[0], f"{time.time()-t0:.0f} s")
    return s
