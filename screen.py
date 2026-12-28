"""Re-evaluate stored norm tests, both contact completions and separating inequalities."""
from physics import *
from itertools import product
from types import SimpleNamespace
op=lambda A:np.linalg.norm(A,2)
def metric(q):return q.U
def off(x):return x-np.diag(np.diag(x))
class Test:
 def cap(self,v):return min(v,1/abs(self.k)) if self.k else v
 def lower(self,bound):
  # ||C|| >= ||(AR-B) X+||/|t| and the reverse bound simultaneously.
  # z-interval midpoint spectral norm minus spectral Lipschitz radius on each cell
  s=self.cap(bound)
  if s<=0:return np.inf
  if self.fixed:return max(op(a+b) for a,b,c in self.maps)/s
  u=np.linspace(0,s,65);w=self.k*u;z=np.sqrt(np.maximum(1-w*w,0))
  mid=lambda v:(v[1:]+v[:-1])/2
  o=np.array(self.signs)
  def test(a,b,c):
   V=a+np.outer(o[:,1],mid(z))[:,:,None,None]*b+np.outer(o[:,0],mid(w))[:,:,None,None]*c
   norm=np.linalg.svd(V,compute_uv=False)[:,:,0]
   return (norm-(op(b)*abs(np.diff(z))+op(c)*abs(np.diff(w)))/2)/u[1:]
  return max(0.,np.min(np.maximum(*[test(*v) for v in self.maps])))
def check(q,cap,eps,rows,primary):
 D={}
 for v in rows:
  phase=json.loads(v['phase'])
  if primary and phase!=[1,1,1]:continue
  s=int(v['sig']);dt=int(v['dt']);side=int(v['side'])
  A,B,X,Rw=(q.A,q.B,q.X,q.rw) if side==0 else (q.B,q.A,q.Xp,q.rw.T)
  t=min(cap,eps/q.cost)
  Z=s*A-B;T=dt*q.k*A@Rw
  J=-s*A*q.k**2*t/(1+np.sqrt(1-(q.k*t)**2))
  if v['tag']=='direct':
   p=np.linalg.pinv(X)
   margin=op(Z@p)/t-op(T@p)-op(J@p)-cap
  else:
   W=json.loads(v['dual']);F,H,C=[np.array(W[k]) for k in ('F','H','J')]
   U=metric(q)*np.array([1,1,*phase,*([1]*(q.n-5))])[:,None]
   G=F@X.T;G[5,:5]-=C;G=(G.T+G)/2-U@off(H)@U.T
   lower=np.sum(F*Z)/t+np.sum(F*T)+min(0.,np.sum(J*F))
   assert np.sum(F*Z)>0
   margin=lower-cap*sum(abs(np.linalg.eigvalsh(G)))-eps*sum(abs(np.linalg.eigvalsh(H)))-.1*op(C)
   assert abs(margin-float(v['gap']))<1.e-8
  D[tuple(phase),s,dt]=margin
 assert len(D)==(4 if primary else 32) and min(D.values())>1e-7
 return min(D.values())

def main():
 d=np.load('data/screen.npz')
 v=old(18,'dual');sums={'yes':0,'dual':0,'scale':0}
 for row,r,prior in zip(old(18,'completion'),old(27,'roots'),old(18,'decisions')):
  i=row['id'];assert i==r['id']==prior['id']
  q=Test();q.n=6
  for k in ['A','B','h','D','L']:setattr(q,k,d[i+'_'+k])
  A,B,h=q.A,q.B,q.h;L0=d['leading'];u=q.L[0]/L0[0]
  q.cost=np.ptp((h*q.L**2/L0**2)[:5])/(2*u**2)
  q.X=h[:,None]*B;q.Xp=h[:,None]*A
  q.fixed=r['branch']=='fixed';p=-1 if r['branch']=='reflection' else 1
  q.k=0. if q.fixed else (A.T@q.X)[0,1]/(q.D[0,0]-q.D[1,1])
  q.rw=np.array([[0.,-1],[p,0.]]);q.signs=list(product([1,-1],repeat=2))
  q.maps=[]
  for F,G,X,J in [(A,B,q.X,q.rw),(B,A,q.Xp,q.rw.T)]:
   Y=np.linalg.pinv(X)
   q.maps.append((-G@Y,F@np.diag([1,p])@Y,F@J@Y))
  lower=q.lower(min(1,.2/q.cost));assert abs(lower-float(row['lower']))<1e-8
  l=np.sqrt(3);b=np.sqrt(5)
  U=np.zeros((6,4))
  U[[0,2,3,4]]=[[1/(2*l),.5,b/(2*l),.5],[1/l,.5,-b/(2*l),0],[-1/6,-1/(2*l),-b/6,l/2],[b/3,-b/(2*l),1/6,0]]
  q.U=(u*L0/q.L)[:,None]*U
  if lower>1:tag='scale'
  elif row['status']=='yes':
   tag='yes';C,Cp=[a(row,k) for k in ['C','Cp']];t=float(row['t'])
   for c in [C,Cp]:
    assert op(c)<=1 and op(c[5,:5])<=.1 and op(off(q.U.T@c@q.U))<=.2
   assert abs(t)<=1 and abs(t)*q.cost<=.2 and q.fixed
   M=np.eye(6)+C@np.diag(t*h)
   assert op(M@B-A)+op(M@Cp-C)+op(A.T@np.diag(t*h)@B)<1e-10
  else:
   tag='dual';print('minimum sign-branch gap',i,check(q,1,.2,[t for t in v if t['id']==i],False))
  assert tag==prior['combined1_20']
  sums[tag]+=1
 assert sums==dict(yes=2,dual=3,scale=12)
 print('finite scale and spin test',sums)
if __name__=='__main__':main()
