"""Posed, muscled body: writes work arrays and renders chosen views. usage: m04.py out size views cols [noctl] [reuse]"""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, trimesh, body, quick, time, muscle, fit, wrap as wr, hair
from PIL import Image
from atlas_pose import *
t=time.time(); s=Figure(); h,n=muscle.bulk(s); s.V=s.V.copy(); s.V[:s.n]+=n*h[:,None]; r=muscle.Relief(s); muscle.sculpt(r); muscle.neck(r); f=r.field()*muscle.tension(r,s)
make(fig=s); X=s.skin(); A,Q=X,s.F
for _ in range(2): A,Q,_=body.subdivide(A,Q)
N=np.asarray(trimesh.Trimesh(A,body.tris(Q),process=False).vertex_normals); A=muscle.soften(muscle.smooth_near(A+N*f[:,None],Q,muscle.elbows(s)),Q,3); print({k:v[0].tolist() for k,v in s.log.items() if k[0]=='L'}); m=trimesh.Trimesh(A,body.tris(Q),process=False); e=fit.swept(A); print("inside envelope", int((e<0).sum()), e.min().round(1), "bounds", A.min(0).round(1), A.max(0).round(1), round(time.time()-t,1),"s")
np.savez("posed.npz",A=A,Q=Q,f=f,W=r.W.astype(np.float32)); Y,wf,_=wr.wrap2(A,Q,r.V,s.c['mm_per_unit'],lo=-.35,hi=1.75); cloth=trimesh.Trimesh(Y,wf,process=False)
import pickle; pickle.dump(dict(H=s.H,P=s.P,G=s.G,k=s.c['mm_per_unit'],V=r.V),open('fig.pkl','wb'))
W2=trimesh.creation.cylinder(1,18,sections=120); W2.vertices=W2.vertices*[78,85,1]+[0,5,9]
parts=[(m,quick.STONE),(W2,(.62,.6,.56)),(cloth,(.60,.53,.43))]; hp=hair.make(s,A,Q); parts+=[(p,quick.STONE) for p in hp]; import pickle; pickle.dump([(np.asarray(p.vertices),np.asarray(p.faces)) for p in hp],open('hair.pkl','wb')); hv=np.concatenate([p.vertices for p in hp]); print('hair to controller path', fit.swept(hv).min().round(2))
if "noctl" not in sys.argv: parts+=[(fit.place("ctl.stl"),quick.WHITE),(fit.place("st.stl"),quick.DARK)]
c=lambda e,at,w: dict(eye=e,at=np.array(at,float),w=w); at=(0,0,128); K1=(-.95,-.55,.22); K2=(-.93,.42,.40)
v=dict(f=(c((0,-1,.10),at,265),K1),q=(c((-.7,-.75,.15),at,265),(-.95,.05,.38)),q2=(c((.7,-.75,.15),at,265),(-.75,-.6,.5)),r=(c((-1,-.05,.1),at,265),(-.5,-.9,.55)),b=(c((-.1,1,.15),at,265),K2),br=(c((-.65,.8,.2),at,265),(-.95,.1,.6)),
 t=(c((-.2,-1,.02),(-2,-20,128),118),K1),tb=(c((-.15,1,.2),(0,10,135),125),K2),al=(c((.55,-1,.15),(70,-10,165),95),K1),ar=(c((-1,-.5,.15),(-70,-10,165),95),(-.2,-.95,.6)),hr=(c((-1,-.25,.1),(-82,-5,205),90),(-.2,-.9,.6)),hl=(c((.5,-1,.1),(82,-5,205),90),(-.6,-.8,.5)),hf=(c((0,-1,.05),(8,-52,188),75),(-.8,-.55,.5)),hq=(c((-.7,-.75,.1),(8,-52,188),75),(-.2,-.9,.7)),lg=(c((.2,-1,.05),(20,-20,75),130),K1))
N=int(sys.argv[2]); quick.shoot(parts,[dict(v[x][0],key=v[x][1]) for x in sys.argv[3].split(",")],sys.argv[1],N,int(sys.argv[4]),spp=6,angle=80); print(round(time.time()-t,1),"s")
