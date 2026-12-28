"""Finite exact arithmetic falsification. Does not estimate physical parameters."""
from common import *
from itertools import product
from sympy import Matrix,eye,zeros,diag,symbols,expand,Rational
from collections import Counter
cfg=conf['T1'];D=diag(*cfg['reducedD'])
def pred(A,B,L,O):
 J=[i for i in range(A.rows) if L[i,i]]
 V=B.extract(J,[0,1]);Z=(A*O).extract(J,[0,1])
 comm=A.T*L*B==O*D-D*O
 same=V.rank()==Z.rank()==V.col_join(Z).rank()
 outside=V.col_join(A*O-B).rank()==V.rank()
 return comm,same,outside
def oracle(A,B,L,O):
 # Derive RHS from the production identity only, at two regular points.
 # Two input currents span the bare space. No commutator or support test.
 n=A.rows;I=eye(n)
 rhs=[]
 for x in cfg['twoPoints']:
  d=D-x*eye(2);P=A*d.inv();P1=B*d.inv()*O.T
  rhs.append((P-(I+P*A.T*L)*P1)*O*d)
 if rhs[0]!=rhs[1]:return 'energy',None
 C=zeros(n);u=[]
 for i in range(n):
  for j in range(i+1):
   t=symbols(f'c{i}_{j}');u.append(t);C[i,j]=C[j,i]=t
 M=C*L*B-rhs[0]
 rows=[[v.coeff(t) for t in u]+[-v.xreplace(dict.fromkeys(u,0))] for v in M]
 Z,piv=Matrix(rows).rref()
 if len(u) in piv:return 'linear',None
 free=[i for i in range(len(u)) if i not in piv]
 C=C.xreplace({u[i]:Z[j,-1]-sum(Z[j,k]*u[k] for k in free) for j,i in enumerate(piv)})
 det=expand((I+C*L).det(method='berkowitz'))
 if det==0:return 'singular',None
 # A nonzero polynomial over Q stays nonzero for some small integers.
 for i in free:
  for v in range(n+1):
   if det.subs(u[i],v)!=0:
    C=C.subs(u[i],v);det=det.subs(u[i],v);break
 U=I+C*L
 assert U.det()!=0
 Cp=U.inv()*C
 assert Cp==Cp.T
 # After clearing det(d)^2 the degree is at most four.
 for x in cfg['identityPoints']:
  di=(D-x*eye(2)).inv();P=A*di;P1=B*di*O.T
  K=C+P*A.T;K1=Cp+B*di*B.T
  assert K-K1==K*L*K1 and P-P1==K*L*P1
 return 'accept',C
def fixtures():
 R=cfg['alphabet']
 Os=[Matrix([[a,b],[-c*b,c*a]]) for a,b in product(R,repeat=2) if a*a+b*b==1 for c in [1,-1]]
 for flat in product(R,repeat=4):
  B=Matrix(2,2,flat)
  if B.det()==0:continue
  for O,shift in product(Os,product(R,repeat=2)):
   yield 'grid2',eye(2),B,diag(*shift),O
 # Partially supported shifts with isotropic and inactive rows.
 B=Matrix([[1,0],[1,0],[0,1]])
 for c,r,v in product([-2,-1,0,1,2],R,[-1,1,2]):
  A=Matrix([[c,0],[c,0],[r,v]])
  if A.rank()==2:
   for a,b in product([-1,1],repeat=2):yield 'partial3',A,B,diag(1,-1,0),diag(a,b)
 # A specified second column and a full-rank active block.
 for i,j in product([-2,-1,1,2],repeat=2):
  B=Matrix([[1,0],[1,0],[0,1],[0,1]])
  A=Matrix([[i,0],[i,0],[j,1],[j,1]])
  yield 'shared4',A,B,diag(1,-1,1,-1),eye(2)
 for O in Os:
  if O[0,1]==0:continue
  for x,y in product([-1,1],repeat=2):
   A=eye(2).col_join(Matrix([[1,1]]))
   B=(diag(x,y)*(O*D-D*O)).col_join(Matrix([[2,-1]]))
   yield 'rotate3',A,B,diag(x,y,0),O
def controls():
 a=[]
 def case(name,A,B,L,O,want):
  bits=pred(A,B,L,O)
  typ,C=oracle(A,B,L,O)
  assert typ==want
  a.append(dict(test=name,A=str(A.tolist()),B=str(B.tolist()),shift=str(L.diagonal().tolist()[0]),O=str(O.tolist()),comm=int(bits[0]),same=int(bits[1]),outside=int(bits[2]),oracle=typ))
 M=Matrix([[0,0],[1,0],[0,1]]);N=Matrix([[1,0],[1,0],[0,1]])
 case('drop_support_equality',M,N,diag(1,0,0),eye(2),'singular')
 case('drop_complement',diag(1,1,2)*N,N,diag(1,-1,0),eye(2),'linear')
 case('drop_commutator',eye(2),eye(2),eye(2),eye(2),'energy')
 case('drop_empty_support_test',eye(2),2*eye(2),zeros(2),eye(2),'linear')
 case('valid_partial',diag(2,2,1)*N,N,diag(1,-1,0),eye(2),'accept')
 case('reflection_fixes_one_source',eye(2),diag(1,-1),zeros(2),diag(1,-1),'accept')
 # Outside the regularity assumption. Here C is unique since L*B is invertible.
 A=eye(2);B=Matrix([[0,1],[1,0]]);O=Matrix([[0,-1],[1,0]])
 case('regularity_trap',A,B,eye(2),O,'accept')
 C=oracle(A,B,eye(2),O)[1];assert C==diag(-2,0)
 x=symbols('x');K=C+(D-x*eye(2)).inv();G=diag(0,1-x)
 assert (eye(2)-K*G).det()==0
 # Rank loss makes a bare-current component invisible.
 W=diag(1,0);b=Matrix([1,0]);bp=Matrix([1,1])
 assert W*(D-x*eye(2)).inv()*(b-bp)==zeros(2,1) and b.dot(b)!=bp.dot(bp)
 table('inverse_controls',a)
if __name__=='__main__':
 counts=Counter()
 for group,A,B,L,O in fixtures():
  flags=pred(A,B,L,O);state,C=oracle(A,B,L,O)
  assert all(flags)==(state=='accept'),(group,A,B,L,O,flags,state)
  counts[group,state]+=1
 names=sorted(set(k[0] for k in counts))
 table('inverse',[dict(group=g,**{k:counts[g,k] for k in ['energy','linear','singular','accept']},mismatch=0) for g in names])
 controls()
 print('exact cases',sum(counts.values()),counts,flush=True)
