"""The pose itself: every angle that makes this figure the Farnese Atlas."""
import numpy as np, fit
from pose import *
def look(up, face): u = unit(up); f = np.asarray(face, float); f = unit(f-u*(f@u)); return np.stack([np.cross(u, f), -f, u], 1)   # rest: left +X, back +Y, up +Z
def slerp(A, B, t): return A@Rot.from_rotvec(Rot.from_matrix(A.T@B).as_rotvec()*t).as_matrix()
POSE = dict(side={"spine03": -1, "spine02": -2, "spine01": -2}, twist={"spine03": -1, "spine02": -2, "spine01": -2}, clav_up=6, clav_back=3, acro_up=6,
    neck=((.10, -.80, .60), (-.10, -.60, -.80), .75), head=((.42, -.66, .62), (-.36, -.80, -.48)),
    hand=dict(v=54, w=19, axis=(0, -.34, .94), lean=-.22, roll=24, lift=7.0, spread=(6, 1, -4, -9)), elbow=(1, .15, -.75), arm_root_twist=.35,
    lfoot=dict(x=40, y=-24, yaw=12, knee=(.50, -1, .35)), rknee=dict(x=-24, z=28.2), rfoot=dict(x=-33, z=44, pitch=99, yaw=-5, toe=8))
def make(c=C, fig=None, **over):
    o = {**POSE, **over}; s = fig or Figure(c); b = c["spine_bend_deg"]
    L = {x: rz(o["twist"].get(x, 0))@ry(o["side"].get(x, 0))@rx(a) for x, a in b.items()}
    for d, sg in (("L", 1), ("R", -1)): L[f"clavicle.{d}"] = rz(sg*o["clav_back"])@ry(-sg*o["clav_up"]); L[f"shoulder01.{d}"] = ry(-sg*o["acro_up"])
    chest = np.eye(3)
    for x in ("root", "spine05", "spine04", "spine03", "spine02", "spine01"): chest = chest@L.get(x, np.eye(3))
    nk, hd = look(*o["neck"][:2]), look(*o["head"]); t = o["neck"][2]; n1 = slerp(chest, nk, t); n2 = nk; n3 = slerp(nk, hd, .5); L["neck01"] = chest.T@n1; L["neck02"] = n1.T@n2; L["neck03"] = n2.T@n3; L["head"] = n3.T@hd
    q = dict(local=L, abs={}, root=np.zeros(3)); G, P = {}, {}
    for x in s.r.order:
        p = s.r.par[x]; G[x] = (np.eye(3) if p is None else G[p])@L.get(x, np.eye(3)); P[x] = np.zeros(3) if p is None else P[p]+G[p]@(s.H[x]-s.H[p])
    q["root"] = np.array(c["shoulder_mid"], float)-(P["upperarm01.L"]+P["upperarm01.R"])/2; top = c["base"][2]
    for d, sg in (("L", 1), ("R", -1)):
        h = o["hand"]; m = np.radians(h["roll"]); at = fit.world([sg*90, h["v"], h["w"]]); n_in = np.array([-sg*np.cos(m), 0, np.sin(m)]); e = h["lift"]+c["clearance"]
        for _ in range(60): at = at+n_in*(fit.swept(at[None])[0]-e)*.7
        arm, ab = solve_hand(s, d, at, np.array([-sg*h["lean"], *h["axis"][1:]]), n_in, spread=h["spread"]); q["abs"].update(ab); arm["bend"] = np.array(o["elbow"], float)*[sg, 1, 1]; arm["root_twist"] = o["arm_root_twist"]; q[d] = dict(arm_goal=arm)
    sole = s.V[:s.n][s.r.W[:s.n, s.r.names.index("foot.L")] > .5][:, 2].min(); up = s.H["foot.L"][2]-sole
    lf = o["lfoot"]; q["L"]["leg_goal"] = dict(end=np.array([lf["x"], lf["y"], top+up-.6]), R=rz(lf["yaw"]), bend=np.array(lf["knee"], float), root_twist=.5)
    hip = q["root"]+P["upperleg01.R"]; a = np.linalg.norm(s.H["lowerleg01.R"]-s.H["upperleg01.R"]); bb = np.linalg.norm(s.H["foot.R"]-s.H["lowerleg01.R"]); rk, rf = o["rknee"], o["rfoot"]
    kn = np.array([rk["x"], hip[1]-np.sqrt(max(a*a-(rk["x"]-hip[0])**2-(rk["z"]-hip[2])**2, 0)), rk["z"]]); an = np.array([rf["x"], kn[1]+np.sqrt(bb*bb-(rf["x"]-kn[0])**2-(rf["z"]-kn[2])**2), rf["z"]]); v = an-hip; m = kn-hip; m = m-v*(m@v)/(v@v)
    q["R"]["leg_goal"] = dict(end=an, R=rz(rf["yaw"])@rx(rf["pitch"]), bend=m, root_twist=.5)
    for x in s._sub("foot.R")[1:]: q["abs"][x] = rz(rf["yaw"])@rx(rf["toe"] if x.endswith("-1.R") else rf["toe"]-6)
    s.pose(q); s.q = q; return s
