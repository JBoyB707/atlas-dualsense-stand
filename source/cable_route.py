"""A 4.5 mm USB-C cable for the pictures and the clearance check: plug, bend, down between the pegs, figure eight round the cleat posts, out to the desk."""
import numpy as np, trimesh, fit, plinth
from scipy.interpolate import CubicSpline
def tube(p, r, n=20):
    d = np.gradient(p, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; u = np.cross(d[0], [1, 0, 0]); U = []
    for t in d: u = u-t*(u@t); u /= np.linalg.norm(u); U.append(u)
    U = np.array(U); B = np.cross(d, U); a = np.linspace(0, 2*np.pi, n, endpoint=False); V = (p[:, None]+r*(np.cos(a)[None, :, None]*U[:, None]+np.sin(a)[None, :, None]*B[:, None])).reshape(-1, 3); q = np.arange(len(p)*n).reshape(-1, n); A, C = q[:-1], q[1:]; F = np.r_[np.stack([A, np.roll(A, -1, 1), np.roll(C, -1, 1)], -1).reshape(-1, 3), np.stack([A, np.roll(C, -1, 1), C], -1).reshape(-1, 3)]; k = len(V); s = np.arange(n); e = q[-1]; V = np.r_[V, p[:1], p[-1:]]; F = np.r_[F, np.c_[np.full(n, k), np.roll(q[0], -1), q[0]], np.c_[np.full(n, k+1), e, np.roll(e, -1)]]; m = trimesh.Trimesh(V, F, process=False); m.invert() if m.volume < 0 else None; return m
def make(A, d=4.5):
    t = np.radians(fit.CFG["tilt_deg"]); f = np.array([0, np.cos(t), np.sin(t)]); u = fit.world(np.array([[0, 98.6, 30.]]))[0]; v = np.asarray(A.vertices); y1 = plinth.cy+plinth.b; yc, yo, R = y1-22, y1-7.8, 4.5+d/2+.25
    def surf(x, z): k = v[(np.abs(v[:, 0]-x) < 2.6) & (np.abs(v[:, 2]-z) < 2.6) & (v[:, 1] < 66)]; return k[:, 1].max()+d/2+.5
    down = [(x, z) for x, z in ((0, 186), (.5, 172), (2.6, 163), (.55, 157), (-.55, 147), (-2.6, 141), (0, 128), (2, 112), (2.6, 95), (.55, 89), (-.55, 79), (-2.4, 73), (-1, 63), (2, 52), (5, 41), (7, 32))]
    clear = [(p[0], p[1]) for p in down]; body = v[(np.abs(v[:, 0]) < 12)]
    def s2(x, z):   # cloak surface without the pegs
        k = v[(np.abs(v[:, 0]-x) < 2.2) & (np.abs(v[:, 2]-z) < 2.) & (v[:, 1] < 66)]; return (k[:, 1].max() if z < 71 or 96 < z < 138 else np.percentile(k[:, 1], 90))+d/2+.8
    P = [u+f*22, u+f*29+[0, 0, -.6], u+f*37+[0, 0, -6.], [0, u[1]+38, u[2]-12], [0, u[1]+33, u[2]-30], [1, u[1]+21, u[2]-46]]+[[x, s2(x, z), z] for x, z in down[2:]]
    P += [[R+.6, yc-6, 20], [R, yc-2, 12], [R*.9, yc+3, 7.9], [0, (yc+yo)/2, 7.6], [-R, yo-1, 7.6], [-R*.7, yo+R*.7, 7.7], [0, yo+R, 8.], [R*.7, yo+R*.7, 8.4], [R, yo-1, 9.2], [0, (yc+yo)/2, 12.6], [-R, yc+1, 12.9], [-R*.7, yc-R*.7, 12.9], [0, yc-R, 13.], [R*.7+.6, yc-R*.7-.4, 14.6], [R+.6, yc+2, 15.6], [R+.6, yo, 14.6], [R, yo+9, 12.5], [R+4, yo+24, 5.], [R+12, yo+45, 2.6], [R+30, yo+70, 2.5]]
    P = np.array(P, float); c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1)**.6)]; p = CubicSpline(c, P)(np.linspace(0, c[-1], 700)); w = np.array([0, -np.sin(t), np.cos(t)]); pts = [u+f*s+np.array([x, 0, 0])+w*z for s in (.5, 22) for x in (-3.4, 3.4) for z in (0,)]; M = plinth.m3.Manifold; plug = plinth.T(M.batch_hull([M.sphere(3.1, 32).translate(q.tolist()) for q in pts])); return tube(p, d/2), plug
