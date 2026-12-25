"""Temporary plain wrap for sketches: the skin round the pelvis, pushed out and smoothed. Not part of the model."""
import numpy as np, trimesh
def wrap(fig, X, lo=-1.55, hi=1.95, off=3.2):
    k=fig.c["mm_per_unit"]; V=fig.V[:fig.n]/k; F=fig.F; c=V[F].mean(1); ok=(c[:,2]>lo-.12*np.sin(c[:,0]*9))&(c[:,2]<hi+.1*np.sin(c[:,0]*5))&(abs(c[:,0])<2.6); f=F[ok]; A=fig.nbr(); Y=X.copy()
    for _ in range(14): Y=.4*Y+.6*(A@Y)
    n=trimesh.Trimesh(Y,np.r_[f[:,[0,1,2]],f[:,[0,2,3]]],process=False).vertex_normals; a=np.arctan2(V[:,1],V[:,0]-np.sign(V[:,0])*.9*(V[:,2]<.3)); Y=Y+n*(off+.8*np.sin(a*9+V[:,2]*3.2))[:,None]
    return Y,f

def wrap2(A, Q, rest, k, lo=-1.5, hi=2.05, off=2.2):
    """Same, on the muscled fine mesh: smooth the skin first, then push out past every bulge."""
    import scipy.sparse as sp
    V=rest/k; n=len(A); E=np.stack([Q,np.roll(Q,-1,1)],2).reshape(-1,2); M=sp.coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr(); M=sp.diags(1/np.maximum(np.asarray(M.sum(1)).ravel(),1))@M; Y=A.copy()
    for _ in range(120): Y=.35*Y+.65*(M@Y)
    c=V[Q].mean(1); f=Q[(c[:,2]>lo-.6)&(c[:,2]<hi+.6)&(abs(c[:,0])<2.7)]; N=np.asarray(trimesh.Trimesh(Y,np.r_[f[:,[0,1,2]],f[:,[0,2,3]]],process=False).vertex_normals); d=np.maximum(((A-Y)*N).sum(1),0); 
    for _ in range(60): d=np.maximum(d,.0)*.4+.6*(M@d)
    a=np.arctan2(V[:,1],V[:,0]-np.sign(V[:,0])*.9*(V[:,2]<.3)); Y=Y+N*(d*1.6+off+.7*np.sin(a*9+V[:,2]*3.2))[:,None]; T=np.r_[f[:,[0,1,2]],f[:,[0,2,3]]]
    import body
    z=V[:,2]+.10*np.sin(V[:,0]*6+V[:,1]*4); P,T,_=body.clip(np.c_[Y,z],T,z-lo); P,T,_=body.clip(P,T,hi-P[:,3]); return P[:,:3],T,None
