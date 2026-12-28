"""Check the two stored completions at the exact isolated zeros.
The starting decimal data are the same binary64 numbers used in roots.py.
No refit. Reimpose the contact equation, keeping its free symmetric block.
"""
from roots import arb, arb_mat, ctx, q, basis, terms, old, s, nz
from itertools import combinations
import numpy as np
import json
ctx.prec=224
def identity(n):
    return arb_mat([[int(i==j) for j in range(n)] for i in range(n)])
def diag(v):
    return arb_mat([[a if i==j else 0 for j in range(len(v))] for i,a in enumerate(v)])
def off(A):
    return A-diag([A[i,i] for i in range(A.nrows())])
def check_norm(A,cap):
    # Sylvester criterion for the strict spectral norm bound.
    W=identity(A.ncols())-A.transpose()*A*(1/(cap*cap))
    minors=[arb_mat([row[:i] for row in W.tolist()[:i]]).det() for i in range(1,1+A.ncols())]
    assert all(x>0 for x in minors)
    return min(float(x.lower()) for x in minors)
def maximum(A):
    return max(float(abs(t).upper()) for t in A.entries())
def point(x):return arb_mat([[q(t) for t in row] for row in x])
def metrics():
    from flint import acb
    A=[];B=[]
    for i,m in enumerate(('1.870','1.865','1.870','2.01026','2.01026','2.01026')):
        a=arb(m);b=arb('2.010') if i==2 else a
        s=arb('4.23')**2
        r=(s-(a+b)**2)*(s-(a-b)*(a-b))/(4*s)
        l=3 if i==5 else 1
        cut=arb('1') if i<3 else arb('0.49')
        norm=arb.pi()*r**l*r.sqrt()
        def kernel(p,analytic):
            # Cancel the two powers of p in s(p)-s(0) before integration.
            u=(p*p+a*a).sqrt(analytic=analytic)
            v=(p*p+b*b).sqrt(analytic=analytic)
            step=(1/(u+a)+1/(v+b))*(u+v+a+b)
            return 2*(u+v)**2*(p*p if l==1 else (p*p)*(p*p)*(p*p))*((r-p*p)/cut).exp()/(u*v*step*norm)
        c=acb.integral(kernel,0,1,abs_tol=1e-36,rel_tol=1e-36)
        assert c.imag.contains(0) and c.real>0 and c.real.rad()<arb('1e-27')
        A.append(c.real.sqrt())
        B.append((arb('0.7')**(2*l+1)/(r**l*r.sqrt())*(r/cut).exp()).sqrt())
    return A,B
def complete(case):
    d=np.load('data/contacts.npz')
    row,=[t for t in old(27,'roots') if t['id']==case]
    assert row['branch']=='fixed'
    match,=[r for r in old(28,'check_isolation') if all(r[k]==row[k] for k in ('branch','scheme','kind','partition'))]
    w,u=basis(row['scheme'],row['kind'])
    groups=[0]+list(map(int,row['partition']))
    def matrices(x):
        a,b,sec,*_=terms(w,x)
        W=arb_mat([[sum(i*j for i,j,k in zip(y,z,groups) if k==n) for n in range(4)]
                    for y,z in ((u,u),(a,b),(u,sec),(a,u))])
        return W,arb_mat([a,u]).transpose(),arb_mat([b,u]).transpose()
    (l,h),=json.loads(match['brackets']);scale=int(match['scale'])
    def sign(n):return s(matrices(arb(n)/scale)[0].det())
    sl=sign(l);assert sl*sign(h)<0
    for _ in range(55):
        mid=l+h;l*=2;h*=2;scale*=2
        sm=sign(mid);assert sm!=0
        if sl==sm:l=mid
        else:h=mid
    assert sign(l)*sign(h)<0
    x=arb(l+h,h-l)/(2*scale)
    W,A,B=matrices(x)
    # At det W=0 a nonzero column of the adjugate spans the null space.
    def column(r):
        return [(-1)**(r+c)*arb_mat([[v for j,v in enumerate(row) if j!=c]
                     for i,row in enumerate(W.tolist()) if i!=r]).det() for c in range(4)]
    co=max((column(r) for r in range(4)),key=lambda v:float(abs(v[0]).mid()))
    assert all(nz(t) for t in co) and W.det().contains(0)
    L=[q(v) for v in d[case+'_L']]
    L0=[q(v) for v in np.load('data/screen.npz')['leading']]
    h0=q(d[case+'_shift'][0])*L[0]**2
    exact,leading=metrics()
    L=[a.union(b) for a,b in zip(L,exact)]
    L0=[a.union(b) for a,b in zip(L0,leading)]
    assert all(v.rad()<arb('1e-13') for v in L+L0)
    raw=[h0*co[k]/co[0] for k in groups]
    shifts=[v/z**2 for v,z in zip(raw,L)]
    assert all(abs(v)<1 for v in shifts)
    c0=(L[0]/L0[0])**2
    spin_shift=[v/z**2 for v,z in zip(raw[:5],L0[:5])]
    assert all(abs(i-j)<arb('0.40')*c0 for i,j in combinations(spin_shift,2))
    D=diag(shifts)
    A=diag(L)*A;B=diag(L)*B
    assert all(v.contains(0) for v in (A.transpose()*D*B).entries())
    X=D*B;Y=A-B
    P=(X.transpose()*X).inv()*X.transpose()
    C0=point(d[case+'_C']);C0=(C0+C0.transpose())*arb('0.5')
    E=Y-C0*X
    # X^T E is symmetric at the root by A^T D B=0.
    T=E*P
    C=C0+T+T.transpose()-P.transpose()*(X.transpose()*E)*P
    U=identity(6)+C*D
    assert nz(U.det())
    Cp=U.inv()*C
    for Z in (C-C.transpose(),Cp-Cp.transpose(),U*B-A,U*Cp-C):
        assert all(v.contains(0) for v in Z.entries())
    a=arb(3).sqrt();b=arb(5).sqrt();z=arb('0.5')
    S=arb_mat([[1/(2*a),z,b/(2*a),z],[0]*4,
               [1/a,z,-b/(2*a),0],[-arb(1)/6,-1/(2*a),-b/6,a/2],
               [b/3,-b/(2*a),arb(1)/6,0],[0]*4])
    Us=diag([L[0]/L0[0]*v/t for v,t in zip(L0,L)])*S
    bounds=[]
    for M in (C,Cp):
        bounds.append(check_norm(M,arb(1)))
        bounds.append(check_norm(off(Us.transpose()*M*Us),arb('0.1999999')))
        bounds.append(check_norm(arb_mat([M.tolist()[5][:5]]),arb('0.10')))
    err=max(maximum(C-point(d[case+'_C'])),maximum(Cp-point(d[case+'_Cp'])))
    assert all(abs(v)<arb('2e-14') for k,M in [('C',C),('Cp',Cp)] for v in (M-point(d[case+'_'+k])).entries())
    lo,hi=(('0.9155','0.9157') if case=='7' else ('1.0891','1.0893'))
    assert arb(lo)<U.det()<arb(hi)
    print('completion',case,'x',str(x),'det(U)',str(U.det()),'smallest_scaled_minor_lower',
          min(bounds),'entrywise_adjustment_upper',err,'spin_limit','0.1999999')
if __name__=='__main__':
    for i in ['7','13']:complete(i)
