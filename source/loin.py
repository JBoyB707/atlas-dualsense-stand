"""v2f: a fold of the cloak slung low across the hips instead of the kilt. Bare hips, thighs and lower belly.
Uses the simulated sheet, keeps a slanting band of it, and carves folds that radiate from a gather at his left hip."""
import numpy as np, trimesh, body, cloth
from scipy import ndimage as nd
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
def ring(a, v): a = np.radians(np.r_[a, a[0]+360]); return CubicSpline(a, np.r_[v, v[0]], bc_type="periodic")
TOP = ring([-160, -110, -70, -35, 0, 35, 70, 110], [9, 13, 19, 20, 15, 9, 3, 5])      # mm below the waist, by angle; 0 = front, + = his left
HEM = ring([-160, -110, -70, -35, 0, 35, 70, 110], [27, 28, 32, 40, 47, 36, 26, 26])
def make(D, I, fig, A, gather=68.):
    S, F = D["skirt"], D["skirtf"]; w = I["waist"]; L = fig["G"]["root"]; S = cloth.relax(S, F, 10, .5)[0]
    m = trimesh.Trimesh(S, F, process=False)
    for _ in range(1): v, F = trimesh.remesh.subdivide(np.c_[S, w], F); S, w = v[:, :3], v[:, 3]
    th = lambda s: (lambda q: np.arctan2(q[:, 0], -q[:, 1]))((s-fig["P"]["root"])@L)
    t = th(S); top = w-TOP(t); hem = HEM(t)+1.5*np.sin(5*t+.6)+.6*np.sin(11*t)-w
    v, F, _ = body.clip(np.c_[S, w, top, hem], F, top); v, F, _ = body.clip(v, F, v[:, 5])
    lab = trimesh.graph.connected_component_labels(trimesh.Trimesh(v[:, :3], F, process=False).face_adjacency, node_count=len(F)); F = F[lab == np.bincount(lab).argmax()]; u, i = np.unique(F, return_inverse=True); v, F = v[u], i.reshape(-1, 3); S, w = v[:, :3], v[:, 3]
    tree = cKDTree(A)                                                                                                         # lay the upper edge back on the skin where the sheet bridges away from the raised thigh
    for _ in range(3):
        d, j = tree.query(S); pull = np.maximum(d-1.8, 0)*np.exp(-np.maximum(w-TOP(th(S)), 0)/9)*.8; S = S+(A[j]-S)/np.maximum(d, 1e-6)[:, None]*pull[:, None]; S = cloth.relax(S, F, 5, .5)[0]
    S, b = cloth.relax(S, F, 6, .5); t = th(S); N = np.array(trimesh.Trimesh(S, F, process=False).vertex_normals); c = S.mean(0); N *= np.sign(((S-c)*N).sum(1).mean())
    g = np.radians(gather); dt = np.angle(np.exp(1j*(t-g))); rel = (w-TOP(t))/np.maximum(HEM(t)-TOP(t), 4)                         # 0 at the upper edge, 1 at the hem
    s = rel*4.6+.9*np.sin(dt*1.3)+.35*np.sin(dt*4.1)+.18*np.sin(9*dt+2)                                                       # swags run across, slanting down from the gather
    ridge = (.5+.5*np.cos(2*np.pi*s*.62))**1.7+.35*(.5+.5*np.cos(2*np.pi*(s*1.37+.3)))**2; far = np.clip(np.abs(dt)/.7, .25, 1)
    p, _ = cloth.dense(S+N*(.4+2.5*ridge*far)[:, None], F, .5); out = {"loin": cloth.solid(p, 1.45, soft=.75)}
    loops = [l for l in cloth.loop(S, b)]; e = min(loops, key=lambda l: np.abs(w[l]-TOP(t[l])).mean()); print("loops", [len(l) for l in loops], "top edge", np.abs(w[e]-TOP(t[e])).mean().round(2))
    W = cloth.smoothloop(S[e], 900, 7); T = np.gradient(W, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); up = L[:, 2]; B = np.cross(T, up); B /= np.linalg.norm(B, axis=1, keepdims=True); B *= np.sign(((W-W.mean(0))*B).sum(1).mean()); a = np.linspace(0, 2*np.pi, 900, endpoint=False)
    pts, rad = [], []                                                                                                         # upper edge: loosely rolled, thick at the gather, thinning out
    thick = .75+.55*np.cos(np.angle(np.exp(1j*(th(W)-g))))
    for j in range(4): ph = a*7+j*np.pi/2+.5*np.sin(3*a+j); r = 1.5*thick+.5; pts.append(W+B*(1.6*thick+r*np.cos(ph)*.8)[:, None]+up*(r*np.sin(ph))[:, None]); rad.append(.95+.75*thick+.2*np.sin(5*a+j))
    out["belt"] = cloth.solid(np.concatenate(pts), np.concatenate(rad), h=.6, soft=.5); return out
