import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, trimesh, fit
A=trimesh.load(sys.argv[1]); L=np.load(sys.argv[2]); assert len(L)==len(A.vertices); C,S,K=fit.place("ctl.stl"),fit.place("st.stl"),trimesh.load("cable.stl")
pal=np.array([[.66,.63,.57],[.85,.10,.06],[.02,.30,.80],[.95,.50,.02],[.10,.60,.12],[.55,.10,.65],[.0,.62,.62],[.90,.75,.02],[.8,.2,.5]]); f=lambda m:(np.asarray(m.vertices,np.float32),np.asarray(m.faces,np.int32))
np.savez("scene.npz",ac=pal[np.minimum(L,8)],**{a+b:x for a,m in zip("acsk",(A,C,S,K)) for b,x in zip("vf",f(m))}); print("labels",np.bincount(L))
