"""Reconstruct the two contact examples and the calibration/beam predictions."""
from common import *
import numpy as np
ix=[4,6,7,8]
def a(t,k):return np.array(json.loads(t[k]))
def measurements():
 return np.array([[float(t[k]) for t in old(25,'rates')] for k in ['E','nb','err']])
def source(e,x):
 s=np.zeros((len(e),14))
 s[:,12:]=x[:2]
 s[:,ix]=np.polynomial.polynomial.polyval((e-4.1112)/.06,x[2:-1].reshape(3,4)).T
 return s
def solve(e,H,W,s,C=0):
 K=np.zeros((len(e),14,14),complex)
 K[:,:12,:12]=H-C;K[:,12:,12:]=e[:,None,None]*np.eye(2)-np.diag([4.11,4.051])
 K[:,:12,12:]=-W;K[:,12:,:12]=-W.T
 f=np.linalg.solve(K,s[:,:,None])[:,:12]
 return f[:,:,0],(H@f)[:,:,0]
def observed(b,W,x,parallel=False):
 e=b['e']
 if parallel:
  c=np.polynomial.chebyshev.chebvander((e-4.11)/.03,8)@x[2:].reshape(9,2)
  s=np.c_[c@np.linalg.qr(W)[0].T,np.tile(x[:2],(len(e),1))]
 else:s=source(e,x)
 f,g=solve(e,b['H'],W,s)
 if parallel:
  from numpy.polynomial import Chebyshev,Polynomial
  j=int(np.linalg.norm(W-np.load('data/real.npz')['V'])<1.e-10)
  row=old(27,'background')[j]
  c=x[2:].reshape(9,2)@np.linalg.qr(W)[0].T
  acoef=[Chebyshev(v).convert(kind=Polynomial)(Polynomial([.04,2])).coef for v in c.T]
  assert abs(np.sqrt(sum(u@u for u in acoef))-float(row['H2norm']))<1e-6
  inclusive=np.sum((f.conj()*(b['H'].imag@f[:,:,None])[:,:,0]).real,axis=1)/np.pi
  assert abs(max(inclusive)-float(row['peak']))<1e-7
 h=g[:,ix]*b['legs'];h[:,1:]=h[:,1:]@b['rotation'].T
 y=np.einsum('ijk,jk->i',b['G'],abs(h)**2)
 if not parallel:y[6:]*=1+.06*x[-1]
 return y
def normal(V):
 z=np.cross(*V[6:9].T)
 return z/np.linalg.norm(z)
def study():
 with np.load('data/real.npz') as f:D=dict(f)
 with np.load('data/response.npz') as f:b=dict(f)
 E,y,err=measurements();e=D['e'];p=D['weight']/sum(D['weight'])
 R,V=D['R'],D['V'];z=normal(V)
 assert np.max(abs(z@V[6:9]))<1e-15
 pars=old(25,'parameters');pair=old(27,'pair')[-3:]
 results=[]
 for j,row in enumerate(pair[:2]):
  t,=[t for t in pars if 'refine_{alt}_{tau}_{seed}'.format(**t)==row['name']]
  x=a(t,'x');pred=observed(b,R,x)
  pull=np.r_[(pred-y)/err,x[-1]]
  assert np.max(abs(pull-a(t,'residual')))<1e-9
  assert abs(pull@pull-float(t['score']))<1e-8
  f,g=solve(e,D['T'],R,source(e,x))
  I=abs(g[:,6:9]@z)**2;cost=p@np.sum(abs(f[:,ix])**2,axis=1)*1.e-6
  assert abs(cost-float(row['cost'])**2)<1.e-13
  print('calibration',j,pull@pull,'projected range',min(I),max(I))
  results.append((pred,I,cost))
 for t in old(26,'parallel'):
  j=int(t['alt']);pred=observed(b,[R,V][j],a(t,'x'),True)
  assert max(abs(pred-a(t,'pred')))<1e-8
  assert abs(max(abs((pred-y)/err))-float(old(27,'background')[j]['maxPull']))<1e-8
 # Recompute the prespecified fixed filter on all 90 records.
 weights=np.array([float(t['w']) for t in old(27,'weights')])
 records={t['name']:t for t in old(27,'fixed')}
 individual={t['name']:t for t in old(26,'individual')}
 xj=(e-4.1112)/.0015
 Vd=np.vander(xj,3,increasing=True)
 n=np.zeros((2,3),int)
 for t in pars:
  key='refine_{alt}_{tau}_{seed}'.format(**t)
  row=records[key];j=int(t['alt']);W=[R,V][j]
  v=np.zeros(12);v[[4,6,7]]=np.linalg.svd(W[[4,6,7]].T)[2][-1]
  C=float(t['tau'])*.001*np.outer(v,v)
  f,g=solve(e,D['T'],W,source(e,a(t,'x')),C)
  cost=p@np.sum(abs(f[:,ix])**2,axis=1)*1.e-6
  m=p@(weights*abs(g[:,6:9]@z)**2)-cost
  assert abs(m-float(row['margin']))<2e-12,(key,m,row['margin'])
  b=individual[key];lam=a(b,'lam')
  assert max(lam)<1 and np.min(np.linalg.eigvalsh(Vd.T@((p*lam)[:,None]*Vd)))>0
  dual=p@((-lam/(1-lam))*abs(g[:,6:9]@z)**2)
  assert abs(max(dual,0.)-float(b['lower'])**2)<1e-11
  assert int(dual>cost)==int(row['adaptive'])
  n[j]+=[1,int(m>0),int(dual>cost)]
 assert n.tolist()==[[48,9,36],[42,0,0]]
 print('number, fixed positive, individual positive',n.tolist())
 return e,p,results
def contacts():
 d=np.load('data/contacts.npz')
 for j in ['7','13']:
  A,B,D,C,Cp,h,E,G=[d[j+'_'+k] for k in ['A','B','D','C','Cp','shift','E','G']]
  U=np.eye(6)+C@np.diag(h)
  assert max(np.max(abs(r)) for r in [A.T@np.diag(h)@B,U@B-A,U@Cp-C])<1e-12
  root=old(27,'roots')[int(j)-1];x=float(root['x'])
  r=old(14,'norm')
  scale=[(1+2*x*float(t['linear'])+x*x*float(t['square']))**(-.5) for t in r]
  c=np.outer(scale,[1,x]).ravel()
  def basis(e):return np.array([a(t,'basis') for t in old(20,'trace') if abs(float(t['E'])-e)<1e-10])
  W=basis(D[0,0]/20)[:,2:];u=basis(4.051)[:,0]
  ten=np.c_[W[:,::2].sum(1),u],np.c_[W@c,u]
  groups=list(map(int,root['partition']));L=d[j+'_L'][:,None]
  for tag,(left,right),grp in [('six',(A/L,B/L),[groups[0]]+groups),('ten',ten,groups*2)]:
   coeff=np.stack([np.outer(v,w).ravel() for v,w in zip(left,right)],axis=1)@np.eye(4)[grp]
   sv=np.linalg.svd(coeff/np.linalg.norm(coeff,axis=1)[:,None],compute_uv=False)
   ref,=[t for t in old(27,'transfer') if t['id']==j and t['basis']==tag]
   assert abs(np.linalg.det(coeff)-float(ref['det']))<1e-12
   assert abs(sv[-1]-float(ref['sigmaMin']))<1e-11
  tab=[t for t in old(27,'amplitudes') if t['id']==j]
  for i,(e,g) in enumerate(zip(E,G)):
   def response(V,H,W):
    P=V@np.linalg.inv(D-20*e*np.eye(2));K=H+P@V.T
    return np.linalg.solve(np.eye(6)-K@W,np.c_[K,P])
   for k,scale in enumerate([1.,1.01]):
    z=abs(response(A,C,g)-response(B,Cp,g+np.diag(h*scale)))
    row=tab[2*i+k]
    assert abs(z[:,:6].max()-float(row['dT']))<1e-12
    assert abs(z[:,6:].max()-float(row['dF']))<1e-12
  print('contact identities, loops and shifted controls',j)
if __name__=='__main__':contacts();study()
