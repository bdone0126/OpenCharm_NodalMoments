"""Audit frozen witnesses directly via the two-state Schur complement, no fit."""
from common import *
import numpy as np
from flint import arb,acb,acb_mat,arb_mat,ctx
from fractions import Fraction as F
def test(bits):
 ctx.prec=bits
 q=lambda x:arb(float(x))
 m=lambda x:acb_mat(x.tolist())
 block=np.load('data/real.npz')
 R=m(block['R']);V=m(block['V'][6:9]);ix=[4,6,7,8]
 tR=R.transpose();tV=V.transpose()
 projector=acb_mat(np.eye(3).tolist())-V*(tV*V).inv()*tV
 raw=[q(x) for x in block['weight']];total=sum(raw);mu=[x/total for x in raw]
 energies=block['e'];X=[(q(e)-arb('4.1112'))/arb('0.0015') for e in energies]
 params=read('data/parameters.csv')
 par=[]
 for key in ['refine_0_0_0','refine_0_0_2']:
  v,=[r for r in params if 'refine_{alt}_{tau}_{seed}'.format(**r)==key]
  assert int(v['tau'])==0 and int(v['alt'])==0
  par.append(list(map(q,json.loads(v['x']))))
 beta=acb_mat([[z[i] for z in par] for i in [0,1]])
 # Evaluate the fitted polynomial in ball arithmetic before solving. Different
 # from reading the rounded per-node sources in the original certificate.
 I=[[],[]];P=[arb(0),arb(0)]
 for k,e in enumerate(energies):
  Hinv=m(block['T'][k]).inv()
  d=acb_mat([[q(e)-q(4.11),0],[0,q(e)-q(4.051)]])
  b=acb_mat(12,2);u=(q(e)-arb('4.1112'))/arb('.06')
  for j,z in enumerate(par):
   for h,row in enumerate(ix):b[row,j]=z[2+h]+u*(z[6+h]+u*z[10+h])
  y=(d-tR*Hinv*R).solve(beta+tR*Hinv*b)
  g=b+R*y;f=Hinv*g
  for j in range(2):
   v=acb_mat([[g[i,j]] for i in ix[1:]])
   r=(v.conjugate().transpose()*projector*v)[0,0]
   assert r.imag.contains(0) and r.real>0
   I[j].append(r.real);P[j]+=mu[k]*sum(abs(f[i,j])**2 for i in ix)/10**6
 def gram(l):
  moments=[sum(a*b*c**i for a,b,c in zip(mu,l,X)) for i in range(5)]
  return [arb_mat([[moments[i+j] for i in range(n)] for j in range(n)]).det() for n in [1,2,3]]
 def combine(d,r,x):
  return [(1-x)*a+x*b for a,b in zip(d,r)]
 def dual(l,z):return sum(a*b*c/(b-1) for a,b,c in zip(mu,l,z))
 def primal(v,z):
  return sum(a*(b.sqrt()-abs(acb(v[0])+x*(acb(v[1],v[3])+x*acb(v[2],v[4]))))**2 for a,b,x in zip(mu,z,X))
 def co(r):
  v,l=[list(map(q,json.loads(r[k]))) for k in ['poly','lam']]
  assert len(l)==len(mu) and all(t<1 for t in l) and all(t>0 for t in gram(l))
  return v,l
 a=[];b=[]
 for j,t in enumerate(old(27,'pair')[-3:]):
  v,l=co(t)
  z,c=(I[j],P[j]) if j<2 else (combine(*I,arb(1)/2),sum(P)/2)
  lo=dual(l,z)-c;hi=primal(v,z)-c
  assert hi>lo and (hi<arb('-4.8111e-6') if j==2 else lo>arb('5.64e-6'))
  a.append(dict(bits=bits,name=t['name'],lo=str(lo),hi=str(hi),det=str(gram(l)[-1])))
 t=old(27,'critical')[-1];v,l=co(t);x=q(t['tB']);assert 0<x<1
 J=[[z/c for z in y] for y,c in zip(I,P)]
 left=[dual(l,y) for y in J];hi=primal(v,combine(*J,x))
 assert (1-x)*left[0]+x*left[1]<hi<arb('.0543323')**2
 assert all(t>arb('.0543321')**2 for t in left)
 a.append(dict(bits=bits,name='critical_MeV',lo=str(min(left).sqrt()),hi=str(hi.sqrt()),det=str(gram(l)[-1])))
 for digits in [0,6,9,12,13,14,15]:
  # Representation check only. Use exact decimal rounding of binary inputs.
  vals=l if digits==0 else [arb(format(float(t),f'.{digits}f')) for t in l]
  minors=gram(vals)
  assert all(v>0 or v<0 for v in minors)
  b.append(dict(bits=bits,places=digits or 'archived_binary',m1=str(minors[0]),m2=str(minors[1]),m3=str(minors[2]),positive=int(all(v>0 for v in minors))))
 return a,b
def controls():
 # Uniform d=0 problem on two or three nodes, rational amplitudes.
 rows=[]
 def signed(l,y):return sum((b/(b-1))*v for b,v in zip(l,y))/len(l)
 for i,j in [(a,b) for a in range(1,8) for b in range(a+1,9)]:
  t=F(i+j,2);p=[1-i/t,1-j/t];y=[i*i,j*j]
  assert sum(p)==0 and max(p)<1
  endpoint=signed(p,y);cost=F(1,16)
  assert endpoint==F((i-j)**2,4)>cost
  # reversal uses the reversed multipliers, average is constant.
  rows.append(dict(i=i,j=j,individual=str(endpoint-cost),common=str(-cost)))
 # A true zero: one boundary multiplier equals one. The supremum is 1/4.
 for k in [2,5,10,50,10000]:
  z=1-F(1,k)
  assert 0<F(1,4)-signed([z,-z],[0,1])==F(1,4*(2*k-1))
 # Grid-only nonnegativity differs from a squared modulus, d=1.
 l=[F(1,2),F(-14,100),F(1,20)]
 h=[sum(u*j**n for j,u in enumerate(l)) for n in range(3)]
 val=signed(l,[0,1,2])
 assert h[0]>0 and h[0]*h[2]>h[1]**2 and val>0
 # RMS ball permits a constant fit to amplitudes (0,0,3), pointwise
 # errors <= 1.45 cannot join endpoints. This illustrates relaxation only.
 assert 2<F(145,100)**2<F(3,2)**2
 table('toy',rows)
 print('d=1 grid-only test lower bound',val)
if __name__=='__main__':
 a=[];b=[]
 for n in conf['T2']['bits']:
  x,y=test(n);a+=x;b+=y
 table('moment',a);table('roundoff',b);controls()
 print([(t['name'],t['lo'][:19],t['hi'][:19]) for t in a])
