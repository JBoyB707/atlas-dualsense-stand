import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, trimesh, plinth, cable_route, fit, pathlib
from trimesh.ray.ray_pyembree import RayMeshIntersector
V2=pathlib.Path(__file__).resolve().parents[1]; A=trimesh.load("atlas.stl"); A.export(V2/"atlas_v2.stl"); ra=RayMeshIntersector(A)
c,p=cable_route.make(A); C=fit.place("ctl.stl"); rc=RayMeshIntersector(C)
for n,m in (("cable",c),("plug",p)): q=np.asarray(m.vertices); i=ra.contains_points(q); print(n,"closed",m.is_watertight,"points inside figure",int(i.sum()),"of",len(q),"at",q[i].mean(0).round(0).tolist() if i.any() else "-","| z range of hits",(q[i][:,2].min().round(),q[i][:,2].max().round()) if i.any() else "","| inside controller",int(rc.contains_points(q).sum()))
trimesh.util.concatenate([c,p]).export("cable.stl")
# fit test: his left hand, forearm, upper arm and shoulder seat, cut flat for the bed
M=plinth.M(A); z0=143.; b=(M ^ plinth.box(44,110,-70,34,146,260)); q=max(b.decompose(),key=lambda m:m.volume()); foot=plinth.m3.Manifold.batch_hull([plinth.m3.Manifold.cylinder(3.4,9,8,48).translate([x,y,z0]) for x,y in ((53,-36),(94,-24),(94,8),(53,24))]); q=q+foot; t=plinth.T(q.translate([-70,10,-z0])); t.merge_vertices(); t.export(V2/"fit_test_left_hand.stl"); bot=t.triangles_center[:,2]<.02; print("fit test: closed",t.is_watertight,"bodies",len(q.decompose()),"size",t.extents.round(1),"faces",len(t.faces),"flat foot cm2",round(t.area_faces[bot].sum()/100,1),"cm3",round(t.volume/1000,1))
s=np.asarray(t.vertices)+[70,-10,z0]; e=fit.swept(s); cs=trimesh.sample.sample_surface(C,60000,seed=2)[0]; r2=RayMeshIntersector(trimesh.Trimesh(s,t.faces)); print("fit test touches controller at rest:",int(r2.contains_points(cs).sum()),"| skin within 1.3 mm of the lift path:",round(t.area*float((e<1.3).mean())),"mm2 approx, spots",[s[(e<1.3)&(s[:,2]>a)&(s[:,2]<=b_)].mean(0).round(0).tolist() if ((e<1.3)&(s[:,2]>a)&(s[:,2]<=b_)).any() else None for a,b_ in ((146,190),(190,211),(211,240))])
t.vertices=s; import quick; at=np.array([72,-8,190.]); k=lambda e_,w,l: dict(eye=e_,at=at,w=w,key=l)
quick.shoot([(t,quick.STONE)],[k((-.6,-1,.3),105,(-.9,-.6,.5)),k((-1,.5,.3),105,(-.6,-.6,.6))],"ft.png",600,2,spp=6,angle=50)
