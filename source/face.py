"""Carves eyes, brow, frown and nostril wings into the finished (already fused) mesh. Only the face changes.
usage: face.py in.stl fig.pkl out.stl      frame: head bone, x lateral, -y forward, z up, mm"""
import sys, pickle, numpy as np, trimesh
CX, CZ, HW, UP, LO = 5.45, 146.1, 3.35, 1.95, 1.5      # eye centre, half width, upper and lower lid height
def g(d, s): return np.exp(-(d/s)**2)
def st(x, a, b): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def split(V, F, pick):
    """1-to-4 split of the picked faces; neighbours get a matching split, so the mesh stays closed."""
    n = len(V); E = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); key = E[:, 0].astype(np.int64)*n+E[:, 1]
    mark = np.unique(key[np.repeat(pick, 3)]); pos = np.searchsorted(mark, key); pos[pos == len(mark)] = 0
    hit = (mark[pos] == key).reshape(-1, 3); mid = (n+pos).reshape(-1, 3); V = np.vstack([V, (V[mark//n]+V[mark % n])/2]); k = hit.sum(1); out = [F[k == 0]]
    f, m = F[k == 3], mid[k == 3]; out += [np.c_[f[:, 0], m[:, 0], m[:, 2]], np.c_[m[:, 0], f[:, 1], m[:, 1]], np.c_[m[:, 2], m[:, 1], f[:, 2]], m]
    for i in range(3):
        j, l = (i+1) % 3, (i+2) % 3
        s = (k == 1) & hit[:, i]; f, m = F[s], mid[s, i]; out += [np.c_[f[:, i], m, f[:, l]], np.c_[m, f[:, j], f[:, l]]]
        s = (k == 2) & ~hit[:, i]; f, a, b = F[s], mid[s, j], mid[s, l]; out += [np.c_[a, f[:, l], b], np.c_[f[:, i], f[:, j], a], np.c_[f[:, i], a, b]]
    return V, np.vstack(out)
def field(x, z):
    """Outward displacement in mm, mirrored left and right."""
    x = np.abs(x); t = (x-CX)/HW; tt = np.clip(np.abs(t), 0, 1); zc = CZ-.35*np.clip(-t, 0, 1.2)**2+.1*t    # inner corner sits lower
    up = zc+UP*(1-tt**2.3); lo = zc-LO*(1-tt**2.0); side = np.maximum(np.abs(t)-1, 0)*HW
    du, dl = z-up, lo-z; out = np.hypot(np.maximum(np.maximum(du, dl), 0), side); ins = np.minimum(-du, -dl); near = 1-st(np.abs(t), .9, 1.3); fade = 1-st(np.abs(t), .35, 1.12); inside = (ins > 0) & (side == 0)
    r2 = ((x-CX)/HW)**2+((z-(CZ+.2))/2.1)**2; ball = -.8+1.25*np.sqrt(np.clip(1-.80*r2, 0, 1))
    d = np.where(inside, -.42+(ball+.42)*st(ins, .22, .85), 0)                                            # eyeball, set back at the lid line
    d += np.where(inside, 0, near*(-.42+(np.where(du > dl, .62, .5)+.42)*st(out, 0, .42))*(1-st(out, .75, 1.45)))      # lid edges
    d += fade*-1.05*g(z-(up+1.75), .6)*np.where(z > zc, 1, 0)                                          # crease above the upper lid
    d += -.5*g(z-(lo-1.75), .7)*fade*np.where(z < zc, 1, 0)                                        # under the lower lid
    d += -.75*g(np.hypot((x-(CX-HW-.05))/1., (z-(CZ-.4))/.8), .62)                                      # inner corner
    zb = 149.9+.6*st(x, 1.2, 6.5)-1.7*st(x, 6.5, 11.); d += .7*g(z-zb, 1.25)*st(x, .7, 2.2)*(1-st(x, 9.2, 11.2))   # brow ridge
    d += .35*g(x-2.3, 1.)*g(z-150.6, 1.3)-.5*g(x-1.15-.12*(z-150), .6)*g(z-150.7, 1.5)                              # frown
    return d
def main(src, fig, dst):
    m = trimesh.load(src); f0 = pickle.load(open(fig, "rb")); G, H, P = f0["G"]["head"], f0["H"]["head"], f0["P"]["head"]
    V0, F = np.asarray(m.vertices, float), np.asarray(m.faces); V = V0.copy(); n0 = len(V0); q = lambda v: (v-P)@G+H
    def mask(a):   # 1 on the face skin, exactly 0 at its border and on hair
        x = np.abs(a[:, 0]); return st(a[:, 2], 138.6, 139.6)*(1-st(a[:, 2], 153., 154.5))*(1-st(x, 9.6, 11.))*st(-a[:, 1], 23.2, 24.6)*(a[:, 1] > -36)
    for size in (.45, .26, .16):
        a = q(V); T = a[F]; L = np.linalg.norm(T-np.roll(T, 1, 1), axis=2).max(1); V, F = split(V, F, (mask(T.mean(1)) > 0) & (L > size))
    for size in (.13,): a = q(V); T = a[F]; c = T.mean(1); L = np.linalg.norm(T-np.roll(T, 1, 1), axis=2).max(1); V, F = split(V, F, (mask(c) > 0) & (L > size) & (np.abs(np.abs(c[:, 0])-CX) < 4) & (np.abs(c[:, 2]-CZ) < 2.6))   # finest around the eyes
    a = q(V); w0 = mask(a); n = trimesh.Trimesh(V, F, process=False).vertex_normals@G; w = w0*st(-n[:, 1], .2, .55); act = np.where(w0 > 0)[0]
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); s = w0[E[:, 0]] > 0; E = E[s]; deg = np.maximum(np.bincount(E[:, 0], minlength=len(V)), 1)
    for i in range(80):    # takes the facets out of the split skin
        L = np.stack([np.bincount(E[:, 0], a[E[:, 1], c], len(V)) for c in range(3)], 1)/deg[:, None]-a; a[act] += (.5 if i % 2 == 0 else -.52)*w0[act, None]*L[act]
    a[act, 1] -= w[act]*field(a[act, 0], a[act, 2])
    b = a[act]; sx = np.sign(b[:, 0]); a[act, 0] += w0[act]*sx*.6*g(np.abs(b[:, 0])-2.5, 1.1)*g(b[:, 1]+30.3, 1.2)*g(b[:, 2]-140.5, .9)   # nostril wings, pushed sideways
    for i in range(12): L = np.stack([np.bincount(E[:, 0], a[E[:, 1], c], len(V)) for c in range(3)], 1)/deg[:, None]-a; a[act] += (.5 if i % 2 == 0 else -.52)*w0[act, None]*L[act]   # rounds the carved edges
    out = V.copy(); out[act] = (a[act]-H)@G.T+P
    r = trimesh.Trimesh(out, F, process=False); r.export(dst)
    old = np.linalg.norm(out[:n0]-V0, axis=1); print("faces", len(m.faces), "->", len(F), "| moved original vertices", int((old > 0).sum()), "max", old.max().round(2), "| moved box (head frame)", a[act].min(0).round(1), a[act].max(0).round(1), "| closed", r.is_watertight, "| volume", round(r.volume-m.volume, 1), "mm3")
if __name__ == "__main__": main(*sys.argv[1:4])
