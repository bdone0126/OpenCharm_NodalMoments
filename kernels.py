"""Recover the two discrete responses, including their continuum blocks."""
from physics import *
from functools import cache
from scipy.special import roots_legendre
from scipy.linalg import block_diag
import itertools
m=np.array([[1.86966,2.01026],[1.86484,2.00685]])
mu=np.array([.135,.13957])
g=.57/(2*.0924);stop=5.5;par={'anchor':3.80}
extra=[0,5,2,3,4,7,8,9]
factors=np.load('data/screen.npz')['13_L'][[0,2,3,4,5,1,2,3,4,5]]
def mx(x):return np.max(abs(x))
def mom(s,a,b):return (s-(a+b)**2)*(s-(a-b)**2)/(4*s)
@cache
def rule(n):
 x,w=roots_legendre(n);return (x+1)*.5,w*.5
@cache
def packets(c,widths):
 # Hilbert norm in d^3p/(2pi)^3, wave (p cross e) f(p), averaged over a fixed spin axis.
 p,w=rule(192);p=p*6;w=w*6
 F=np.exp(-.5*(p[:,None]/widths)**2)
 J=(F.T*(w*p**4/(3*np.pi**2)))@F
 R=np.linalg.inv(np.linalg.cholesky(J)).T
 X=F@R;v=np.hypot(p,m[c,0])+np.hypot(p,m[c,1])
 H=(X.T*(w*p**4*v/(3*np.pi**2)))@X
 assert mx(R.T@J@R-np.eye(len(widths)))<1e-11
 return R,H
def threshold(a,b):return m[a,0]+m[b,0]+mu[int(a!=b)]
def part(E,a,b,widths,n,cut):
 # p_a is the spectator on the first time ordering; p_b on the second.
 A=m[a,0];B=m[b,0];M=mu[int(a!=b)]
 N=len(widths);z=np.zeros((2*N,2*N))
 if E<=threshold(a,b):return z,z
 u,w=rule(n);t=u*np.pi/2;y=np.sin(t)**2
 s=B+M+(E-A-B-M)*y[:,None];x=2*u[None,:]-1
 pa=mom(E**2,A,s);q=mom(s*s,B,M)
 Ea=(E*E+A*A-s*s)/(2*E)
 Eb=((E-Ea)*(s*s+B*B-M*M)/(2*s)-np.sqrt(pa*q)*x)/s
 pb=Eb*Eb-B*B;kc=(E-Ea-Eb)**2-M*M
 cross=pa*q*(1-x*x)
 jac=np.sqrt(pa*q)/E*(E-A-B-M)*np.pi*np.sin(2*t)[:,None]
 # (1/sqrt2 from C projection)^2; spin-axis average 1/3; pion norm 1/(2 omega).
 measure=(w[:,None]*w[None,:]*jac*Ea*Eb*cross*np.exp(-kc/cut**2)*g*g*(1+int(a!=b))/(96*np.pi**4)).ravel()
 F=np.zeros((n*n,2*N));G=F.copy()
 for c,X,p in [(a,F,pa+0*x),(b,G,pb)]:
  X[:,c*N:(c+1)*N]=np.exp(-.5*p.reshape(-1,1)/np.square(widths))@packets(c,widths)[0]
 S=(F.T*measure)@F+(G.T*measure)@G;J=(F.T*measure)@G
 return S,J+J.T
def block(z,a,b,w,n,cut):
 # Analytic lift of part, with ordinary transposes on both sides
 A=m[a,0];B=m[b,0];M=mu[int(a!=b)]
 u,weights=rule(n);t=u*np.pi/2;s=B+M+(z-A-B-M)*np.sin(t[:,None])**2;x=2*u[None,:]-1
 p=mom(z*z,A,s);q=mom(s*s,B,M);pq=np.sqrt(p*q)
 Ea=(z*z+A*A-s*s)/(2*z);Eb=((z-Ea)*(s*s+B*B-M*M)/(2*s)-pq*x)/s
 pb=Eb*Eb-B*B;kc=(z-Ea-Eb)**2-M*M
 J=pq/z*(z-A-B-M)*np.pi*np.sin(2*t)[:,None]
 measure=(weights[:,None]*weights[None,:]*J*Ea*Eb*p*q*(1-x*x)*np.exp(-kc/cut**2)*g*g*(1+int(a!=b))/(96*np.pi**4)).ravel()
 N=len(w);F=np.zeros((n*n,2*N),complex)
 for c,l in [(a,p+0*x),(b,pb)]:
  F[:,c*N:(c+1)*N]+=np.exp(-.5*l.reshape(-1,1)/np.square(w))@packets(c,w)[0]
 return (F.T*measure)@F
@cache
def bank(w,cut,n,ns):
 t,v=rule(ns);rows=[]
 for a,b in itertools.product(range(2),repeat=2):
  R=threshold(a,b);e=R+(stop-R)*t
  y=np.array([sum(part(x,a,b,w,n,cut)) for x in e])
  rows.append((a,b,R,e,v*(stop-R),y))
 return rows
def selfenergy(z,w,cut,n,ns,k0=0):
 z=complex(z);sub=par['anchor'];N=2*len(w)
 S=np.zeros((N,N),complex);P=np.zeros_like(S);W=np.zeros_like(S)
 for a,b,lo,e,v,y in bank(w,cut,n,ns):
  u=block(z,a,b,w,n,cut);W+=u
  m=((z-sub)/(e-sub))**k0
  S+=np.einsum('i,ijk->jk',v/(z-e),y*m[:,None,None]-u)+u*(np.log((z-lo)/(stop-z))-1j*np.pi)
  for j in range(k0):P+=np.einsum('i,ijk->jk',-v*(z-sub)**j/(e-sub)**(j+1),y)
 return S,P,W
def kinetic(z,w,cut,n,ns,s=0):
 H=block_diag(*[packets(c,w)[1] for c in (0,1)])
 # nested contacts: order each charge's radial slots with stride two only after first two
 N=len(w);idx=np.r_[1,3,np.arange(5,5+2*max(N-2,0),2)][:N]
 idx=np.r_[np.where(idx==3,2,idx),np.r_[3,4,np.arange(6,6+2*max(N-2,0),2)][:N]]
 C=.012*np.cos(idx[:,None]+idx)
 S,P,W=selfenergy(z,w,cut,n,ns,s)
 return z*np.eye(2*N)-H-C-S-P,W,P
def rho(z,i,mode,b=None):
 a=m[i//5,int(i%5!=0)];q=mom(z*z,a,a if b is None else b)
 l=3 if i%5==4 else 1
 if mode=='legacy':return (q/mom(4.11**2,a,a))**(l+.5)
 r=mom(4.23**2,a,a)
 return (q/r)**(l+.5)*np.exp((r-q)/(1 if i%5==0 else .49))/factors[i]**2
def isobar(z,i,n=24):
 # one Dpi leg, fixed neutral pion decay channel, split off the narrow peak
 c=i//5;A=m[c,1];lo=m[c,0]+mu[0];half=[.0000825,.0000537][c]/2
 x,v=rule(n);v0=mom(A*A,m[c,0],mu[0])
 def integrate(end,fold):
  D=[lo,A-.002,A-.0003,A-.00005,A,A+.00005,A+.0003,A+.002,A+.01,A+.03,end]
  h=np.diff(D)[:,None];b=np.array(D[:-1])[:,None]+h*np.sin(x*np.pi/2)**2
  t=mom(b*b,m[c,0],mu[0])/v0
  weight=half*t**1.5/((b-A)**2+half**2)*np.exp(-((b-A)/.025)**2)
  return np.sum(weight*h*(np.pi/2)*v*np.sin(np.pi*x)*(rho(z,i,'matched',b) if fold else 1))
 return integrate(z-A,True)/integrate(A+.19,False)
def phase(z,i,mode,n=24):
 return isobar(z,i,n) if mode=='isobar' and i%5!=0 else rho(z,i,mode)
def full(z,w,h,cut,mode,n,ns,s=0):
 T,W,P=kinetic(z,w,cut,n,ns,s)
 ext=1j*h/np.array([phase(z,i,mode,n) for i in extra])
 return block_diag(T,np.diag(ext)),block_diag(W,np.diag(ext.imag/np.pi)),P
def nodes(j):
 edges=[-12,-8,-6,-4,-2,-1,-.5,0,.5,1,2,4,6,8,12]
 y,v=rule(j)
 off=(np.array(edges[:-1])[:,None]+np.diff(edges)[:,None]*y).ravel()
 dt=(np.diff(edges)[:,None]*v).ravel()
 return off,dt

def main():
 D=np.load('data/real.npz');b=np.load('data/response.npz')
 y,v=rule(14);off,dt=nodes(14);E0=4.1112
 w=dt*np.exp(-.5*(off/1.5)**2)
 assert mx(E0+.001*off-D['e'])<1e-14 and mx(w/w.sum()-D['weight']/sum(D['weight']))<2e-14
 edges=np.unique(np.r_[np.arange(4080,4141,2)/1000,E0+np.array([-3,-2,-1,-.5,0,.5,1,2,3])*.001])
 e=(edges[:-1,None]+np.diff(edges)[:,None]*y).ravel()
 dw=(np.diff(edges)[:,None]*v).ravel()
 assert mx(e-b['e'])<1e-14
 G=np.zeros_like(b['G'])
 for j,t in enumerate(old(25,'rates')):
  h=e-float(t['E']);i=['PP+','TT','TL','LL'].index(t['obs'])
  r=dw*(np.exp(-.5*(h/.0015)**2) if i==0 else (abs(h)<.005))
  G[j,:,i]=r/sum(r)
 assert mx(G-b['G'])<1e-12
 for E,H in [(D['e'],D['T']),(e,b['H'])]:
  R=np.array([full(t,(.36,.65),1.,.72,'isobar',24,112)[0] for t in E])
  print('inverse blocks',len(E),'max difference',mx(R-H))
  assert mx(R-H)<1.e-9
 legs=np.sqrt(np.array([[phase(t,i,'isobar') for i in extra[:1]+extra[2:5]] for t in e])/np.pi)
 assert mx(legs-b['legs'])<1e-12
 # Map ten-wave traces to the contact-normalized coordinates and compare case 13.
 x=float(old(27,'roots')[12]['x']);r=old(14,'norm')
 scale=[(1+2*x*float(z['linear'])+x*x*float(z['square']))**(-.5) for z in r]
 c=np.outer(scale,[1,x]).ravel()
 def basis(e):return np.array([a(t,'basis') for t in old(20,'trace') if float(t['E'])==e])
 W=basis(4.11)[:,2:];u=basis(4.051)[:,0]
 for k,z in [('R',W[:,::2].sum(1)),('V',W@c)]:
  Z=.05*np.c_[z,u]*factors[:,None]
  assert mx(Z[[1,6]+extra]-D[k][[0,2]+list(range(4,12))])<1e-12
 print('quadrature, legs and case 13 vertices agree')
if __name__=='__main__':main()
