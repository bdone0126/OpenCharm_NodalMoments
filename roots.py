"""Independent critical determinant isolation, original grids and degrees, no vertex solver imports."""
from common import *
from itertools import permutations,combinations,product
from functools import lru_cache
from flint import arb,arb_mat,ctx
ctx.prec=224
q=lambda x:arb(float(x))
def nz(t):
 assert t.is_finite()
 return t>0 or t<0
def s(t):return 1 if t>0 else -1 if t<0 else 0
norms=[(q(t['linear']),q(t['square'])) for t in old(14,'norm')]
M=old(16,'match');grid=old(14,'grid');V16=old(16,'vertices')
def basis(sch,kind):
 u,=[a for a in M if a['scheme']==sch and float(a['E'])==4.051 and a['s']=='999']
 u=[q(u[j]) for j in 'PPc PPn PV P0 P2 F2'.split()]
 def columns(t):return [q(t['a'+str(k)]) for k in range(2,10)]
 if kind=='BS':
  return [columns(t) for t in V16 if t['scheme']==sch and float(t['E'])==4.11],u
 # Evaluate the same degree-seven least squares in a shifted power basis.
 mass=q(next(t['M'] for t in old(15,'scheme') if t['scheme']==sch));W=[]
 for i,m in enumerate(['1.87','1.865','1.87','2.01026','2.01026','2.01026']):
  a=arb(m);b=arb('2.01') if i==2 else a
  def momentum(e):return ((e*e-(a+b)**2)*(e*e-(a-b)*(a-b))/(4*e*e))
  r=momentum(arb('4.23'));lam=1 if i<3 else arb('.49');L=3 if i==5 else 1
  X=[];Y=[]
  for t in grid:
   if t['scheme']!=sch or int(t['i'])!=i:continue
   e,p=q(t['x']),q(t['p']);x=(e-mass)*10
   z=(1+int(i==2))*r**(arb(L)/2+arb(1)/4)*((momentum(e)-r)/(2*lam)).exp()/(p**L*e*(arb('2.4')*arb.pi()).sqrt())
   X.append([x**j for j in range(8)]);Y.append([z*v for v in columns(t)])
  X=arb_mat(X);T=X.transpose();W.append((T*X).solve(T*arb_mat(Y)).tolist()[0])
 return W,u
def terms(W,x):
 # Secant coefficients w=(1/sqrt(Q)-1)/x and 1/sqrt(Q), with derivatives.
 g=[];dg=[]
 for l,h in norms:
  r=(1+2*l*x+h*x*x).sqrt();rp=(l+h*x)/r
  z=r*(1+r);v=2*l+h*x
  g.extend([-v/z,1/r]);dg.extend([v*(1+2*r)*rp/(z*z)-h/z,-rp/(r*r)])
 dot=lambda a,b:sum(v*w for v,w in zip(a,b))
 a=[sum(r[::2]) for r in W];sec=[dot(r,g) for r in W];ds=[dot(r,dg) for r in W]
 b=[v+x*w for v,w in zip(a,sec)];db=[v+x*w for v,w in zip(sec,ds)]
 return a,b,sec,db,ds
@lru_cache(None)
def perm(n):
 return [(p,(-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))) for p in permutations(range(n))]
def det(M):
 v=arb(0)
 for p,sign in perm(len(M)):
  t=arb(sign)
  for r,j in zip(M,p):t*=r[j]
  v+=t
 return v
def groups():
 # Enumerate equivalence relations independently by canonical first-occurrence labelling.
 for k in (3,4):
  for g in product(range(k),repeat=5):
   if len(set(g))==k and sorted(range(k),key=g.index)==list(range(k)):
    for j in (['fixed'] if k==4 else ['rotation','reflection']):yield (g[0],)+g,j
def certify(W,u,sch,kind):
 @lru_cache(None)
 def vals(a,b):
  x=arb(a+b,b-a)/(2*scale);return terms(W,x)
 scale=20*2**47
 for g,branch in groups():
  def pack(r):return [sum(y for m,y in zip(g,r) if m==k) for k in range(max(g)+1)]
  def rows(l,r):
   a,b,sec,db,ds=vals(l,r)
   refl=branch=='reflection'
   times=lambda y,z:pack([v*w for v,w in zip(y,z)])
   m=[times(u,u),times(a,b),times(u,[i+j for i,j in zip(a,b)] if refl else sec)]
   if branch=='fixed':m.append(times(a,u))
   return m,times(a,db),times(u,db if refl else ds)
  def value(t):return det(rows(t,t)[0])
  stack=[(-2**47,2**47)];roots=[];count=0
  while stack:
   l,r=stack.pop();count+=1;mid=(l+r)//2
   V,dt,du=rows(l,r)
   der=det([V[0],dt,*V[2:]])+det([V[0],V[1],du,*V[3:]])
   if nz(der):
    sl,sr=s(value(l)),s(value(r));assert sl*sr
    if sl==sr:continue
    while r-l>4:
     mid=(l+r)//2;sm=s(value(mid));assert sm
     if sm==sl:l=mid
     else:r=mid
    assert l*r>0
    # A nonzero cofactor gives the unique candidate direction. Verify
    # two independent rows of each prescribed vertex on its active set.
    V=rows(l,r)[0];a,b,*_=vals(l,r);n=len(V);ok=False
    for k in range(n):
     h=[det([[v for j,v in enumerate(row) if j!=i] for p,row in enumerate(V) if p!=k]) for i in range(n)]
     for i,j in combinations(range(6),2):
      if all(nz(v) for v in [h[g[i]],h[g[j]],a[i]*u[j]-a[j]*u[i],b[i]*u[j]-b[j]*u[i]]):ok=True
    assert ok;roots.append((l,r));continue
   if nz(value(mid)+arb(0,r-l)/(2*scale)*der):continue
   assert r-l>8,(g,branch,l,r,value(mid),der)
   stack.extend([(l,mid),(mid,r)])
  name=''.join(map(str,g[1:]))
  prior=[r for r in old(27,'roots') if (r['scheme'],r['kind'],r['branch'],r['partition'])==(sch,kind,branch,name)]
  assert len(roots)==len(prior)
  err=[]
  for l,r in roots:
   d=min(abs((l+r)/(2*scale)-float(y['x'])) for y in prior)
   assert d<1e-10;err.append(d)
  yield dict(scheme=sch,kind=kind,branch=branch,partition=name,visits=count,roots=len(roots),brackets=json.dumps(roots),scale=scale,maxShift=max(err,default=0.))
def ten():
 rows=[]
 for t in old(27,'roots'):
  if t['id'] not in ['7','13']:continue
  g=list(map(int,t['partition']))*2
  for stress in [0,1]:
   def data(E):
    return [[arb(q(a),stress*q(v['error'])) for a in json.loads(v['basis'])] for v in old(20,'trace') if float(v['E'])==E]
   w=data(4.11 if t['id']=='13' else float(next(z['M'] for z in old(15,'scheme') if z['scheme']=='projected')))
   u=[r[0] for r in data(4.051)]
   l,r,d=map(int,[t['lo'],t['hi'],t['den']]);x=arb(l+r,r-l)/(2*d)
   a,b,*_=terms([r[2:] for r in w],x)
   M=[[sum(v*w for k,v,w in zip(g,y,z) if k==j) for j in range(4)] for y in [a,u] for z in [b,u]]
   value=det(M)
   mid=arb_mat([[x.mid() for x in row] for row in M]);U=mid.inv()*arb_mat(M)
   # Neumann bound for preconditioned interval matrix
   cost=max(sum(abs(t-int(i==j)) for j,t in enumerate(row)) for i,row in enumerate(U.tolist()))
   if not stress: assert nz(value) and cost<1
   rows.append(dict(id=t['id'],radii='grid_difference' if stress else 'none',det=str(value),defectUpper=float(cost.upper())+1e-15,passRank=int(nz(value) or cost<1)))
 table('transfer',rows)
if __name__=='__main__':
 a=[]
 for sch,kind in product(['legacy','projected'],['BS','old']):
  t=list(certify(*basis(sch,kind),sch,kind));a+=t;print(sch,kind,len(t),sum(r['roots'] for r in t),max(r['maxShift'] for r in t),flush=True)
 table('isolation',a);ten()
