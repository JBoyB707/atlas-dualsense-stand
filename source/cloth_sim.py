"""Blender: settle cloak and loin cloth on the figure. blender -b --factory-startup -P cloth_sim.py -- in.npz out.npz frames"""
import bpy, sys, numpy as np, time
a = sys.argv[sys.argv.index("--")+1:]; D = np.load(a[0]); N = int(a[2]); K = .01; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; t0 = time.time()
def add(name, v, f): m = bpy.data.meshes.new(name); m.from_pydata((v*K).tolist(), [], f.tolist()); m.update(); o = bpy.data.objects.new(name, m); sc.collection.objects.link(o); return o
g = np.linspace(0, 2*np.pi, 96, endpoint=False); ring = np.stack([78*np.cos(g), 5+85*np.sin(g), 0*g+18], 1); pl = add("plinth", np.r_[ring, ring-[0, 0, 18], [[0, 5, 18]]], np.array([[i, (i+1) % 96, 192] for i in range(96)]+[[i+96, (i+1) % 96+96, (i+1) % 96] for i in range(96)]+[[i+96, (i+1) % 96, i] for i in range(96)]))
for o in [pl]+[add(n, D[n[0]+"v"], D[n[0]+"f"]) for n in ("body", "hair", "ctl")]:
    m = o.modifiers.new("c", "COLLISION"); o.collision.thickness_outer = .010; o.collision.cloth_friction = 12; o.collision.use_culling = False
def cloth(name, v, f, pin, bend, shrink, sc_=True):
    o = add(name, v, f); vg = o.vertex_groups.new(name="pin")
    for i in np.nonzero(pin > .02)[0]: vg.add([int(i)], float(min(pin[i], 1)), "REPLACE")
    c = o.modifiers.new("cloth", "CLOTH"); s = c.settings; s.quality = 6; s.mass = .35; s.tension_stiffness = s.compression_stiffness = 18; s.shear_stiffness = 8; s.bending_stiffness = bend; s.air_damping = 2.; s.vertex_group_mass = "pin"; s.shrink_min = shrink; k = c.collision_settings; k.collision_quality = 2; k.distance_min = .010; k.use_self_collision = sc_; k.self_distance_min = .006; c.point_cache.frame_start = 1; c.point_cache.frame_end = N; return o
cl = cloth("cloak", D["cloak"], D["cloakq"], D["pin"], 1.2, -.03); sk = cloth("skirt", D["skirt"], D["skirtf"], np.clip(1-D["waist"]/7, 0, 1), .25, -.09, False); sc.frame_start = 1; sc.frame_end = N
def save():
    dg = bpy.context.evaluated_depsgraph_get(); r = {}
    for n, o in (("cloak", cl), ("skirt", sk)): e = o.evaluated_get(dg); m = e.data; v = np.empty(len(m.vertices)*3); m.vertices.foreach_get("co", v); r[n] = v.reshape(-1, 3)/K
    np.savez(a[1], cloakq=D["cloakq"], skirtf=D["skirtf"], **r)
for i in range(1, N+1):
    sc.frame_set(i)
    print("frame", i, round(time.time()-t0), "s", flush=True)
    if i % 10 == 0 or i == N: save()
print("done", round(time.time()-t0), "s")
