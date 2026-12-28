"""Independent checks of the printed formulae, using only the fixed arrays."""
from pathlib import Path
import csv
import os
import json
import numpy as np
from numpy.linalg import norm
from numpy.polynomial.legendre import leggauss
os.chdir(Path(__file__).resolve().parent)
assert __debug__
data=Path('data')
def rows(k):
    with (data/(k+'.csv')).open() as fp:
        return list(csv.DictReader(fp))
def report(tag,**entry):
    print(tag,json.dumps({k:float(v) for k,v in entry.items()},sort_keys=True))
def rule(a,b,n):
    xx,ww=leggauss(n)
    return (a+b)/2+(b-a)*xx/2,ww*((b-a)/2)
def p_cm(E,a,b):
    return np.sqrt((E-a-b)*(E+a+b)*(E-a+b)*(E+a-b))/(2*E)
def continuum():
    # Independent physical-variable expression for Appendix D.
    # Integrate directly in the cosine with Gauss weights on [-1,1].
    m=[1.86966,1.86484]
    mv=[2.01026,2.00685]
    pi=np.pi
    widths=np.array([.36,.65])
    def wave(p):return np.exp(-.5*(p[...,None]/widths)**2)
    p,weight=rule(0,6,192)
    f=wave(p)
    measure=weight*p**4/(3*pi*pi)
    transform=np.linalg.inv(np.linalg.cholesky(f.T@(measure[:,None]*f)).T)
    u=f@transform
    kinetic=np.zeros((4,4))
    for j in range(2):
        s=slice(2*j,2*j+2)
        kinetic[s,s]=u.T@((measure*(np.hypot(m[j],p)+np.hypot(mv[j],p)))[:,None]*u)
    Hstatic=kinetic+.012*np.cos(np.add.outer(np.arange(1,5),np.arange(1,5)))
    theta,dt=rule(0,pi/2,24)
    z,dz=leggauss(24)
    g=.57/(2*.0924)
    def spectral(E,a,b):
        pion=.135 if a==b else .13957
        lo=m[b]+pion
        gap=E-m[a]-lo
        mass=lo+gap*np.sin(theta[:,None])**2
        dm=dt*gap*np.sin(2*theta)
        p=p_cm(E,m[a],mass)
        q=p_cm(mass,m[b],pion)
        ea=np.hypot(p,m[a])
        eb=(np.hypot(mass,p)*np.hypot(m[b],q)-p*q*z)/mass
        pb=np.sqrt((eb-m[b])*(eb+m[b]))
        k2=(E-ea-eb)**2-pion**2
        f=np.zeros((*eb.shape,4))
        f[:,:,2*a:2*a+2]+=wave(p)@transform
        f[:,:,2*b:2*b+2]+=wave(pb)@transform
        f=f.reshape(-1,4)
        w=(1+(a!=b))*g*g/(96*pi**4)
        w=w*np.outer(dm,dz)*(p*q)**3*(1-z*z)*ea*eb/E*np.exp(-k2/.72**2)
        return f.T@(w.ravel()[:,None]*f)
    bank=[]
    for a,b in np.ndindex((2,2)):
        t=m[a]+m[b]+(.135 if a==b else .13957)
        e,v=rule(t,5.5,112)
        W=np.stack([spectral(E,a,b) for E in e])
        bank.append((a,b,t,e,v,W))
    for file,ek,hk in [('real','e','T'),('response','e','H')]:
        with np.load(data/(file+'.npz')) as inp:
            es,H=inp[ek],inp[hk][:,:4,:4]
        R=[]
        for E in es:
            S=np.zeros((4,4),complex)
            for a,b,t,e,v,W in bank:
                w=spectral(E,a,b)
                S+=np.sum((v/(E-e))[:,None,None]*(W-w),axis=0)
                S+=w*(np.log((E-t)/(5.5-E))-pi*1j)
            R.append(E*np.eye(4)-Hstatic-S)
        R=np.stack(R)
        im_rel=norm(R.imag-H.imag)/norm(H.imag)
        real_max=np.max(abs(R.real-H.real))
        doubled_rel=norm(2*R.imag-H.imag)/norm(H.imag)
        report(file+'_PV',nodes=len(es),im_relative=im_rel,real_max=real_max,
               im_relative_with_factor_two=doubled_rel,min_absorptive_eigenvalue=np.min(np.linalg.eigvalsh(R.imag)))
        assert im_rel<1e-11 and real_max<5e-11 and abs(doubled_rel-1)<1e-11
        assert np.min(np.linalg.eigvalsh(R.imag))>0
def partitions():
    from fractions import Fraction as F
    from itertools import combinations,product
    # Check exact containment, coarser groups and counts without midpoint tolerances.
    r=rows('roots')
    intervals=[]
    for d in rows('check_isolation'):
        scale=int(d['scale'])
        for l,h in json.loads(d['brackets']):
            k=tuple(d[m] for m in ('scheme','kind','branch'))
            x,y=F(l,scale),F(h,scale)
            assert x*y>0
            hits=[int(a['id']) for a in r if k==tuple(a[m] for m in ('scheme','kind','branch'))
                  and a['partition']==d['partition'] and
                  F(int(a['lo']),int(a['den']))<=x<y<=F(int(a['hi']),int(a['den']))]
            assert len(hits)==1
            intervals.append((k,x,y,hits[0]))
    assert sorted(a[-1] for a in intervals)==list(range(1,18))
    sep=[max(l1,l2)-min(h1,h2) for (a,l1,h1,_),(b,l2,h2,_) in combinations(intervals,2) if a==b]
    assert min(sep)>0
    def partition(g):return {ij for ij in combinations(range(5),2) if g[ij[0]]==g[ij[1]]}
    P={n:[partition(x) for x in product(range(n),repeat=5)
         if len(set(x))==n and list(range(n))==sorted(range(n),key=x.index)] for n in range(1,6)}
    assert sum(map(len,P.values()))==52
    for n in [3,4]:
        assert min(sum(p<q for p in P[n]) for m in range(1,n) for q in P[m])>=2
    report('groups',contained=len(intervals),minimum_same_branch_gap=min(sep),partitions=sum(map(len,P.values())))
def algebra():
    import sympy as s
    x,l,h,p,r,a,b,e,g,t,j,L=s.symbols('x l h p r a b e g t j L',positive=True)
    rho=(p**2/r)**(L+s.Rational(1,2))*s.exp((r-p*p)/g**2)
    v=a/p**L*r**(L/2+s.Rational(1,4))*s.exp((p*p-r)/(2*g*g))/(e*s.sqrt(48*s.pi*t))
    assert s.simplify(2*t*rho*v**2-p*a*a/(24*s.pi*e*e))==0
    R=s.sqrt(1+2*l*x+h*x*x)
    assert s.simplify((1/R-1)/x+(2*l+h*x)/(R*(1+R)))==0
    lam=s.symbols('lam')
    assert s.cancel((a-b)**2-lam*b**2+lam*a*a/(1-lam)-((1-lam)*b-a)**2/(1-lam))==0
    assert s.simplify(s.diff(-lam/(1-lam),lam,2)+2/(1-lam)**3)==0
    O=s.Matrix([[s.sqrt(s.Rational(2,3)),-s.sqrt(s.Rational(2,15)),1/s.sqrt(5)],
                [0,-s.sqrt(s.Rational(3,5)),-s.sqrt(s.Rational(2,5))],
                [-1/s.sqrt(3),-2/s.sqrt(15),s.sqrt(s.Rational(2,5))]])
    assert s.simplify(O.T*O)==s.eye(3)
    M=s.Matrix([[0,1],[1,t*g]])*h
    assert s.simplify(M.inv()*s.Matrix([a,b])-s.Matrix([b-t*g*a,a])/h)==s.zeros(2,1)
    z,w=s.symbols('z w')
    D=s.diag(a,b)
    for det in (-1,1):
        U=s.Matrix([[z,-w],[det*w,det*z]])
        assert s.simplify(U*D-D*U-s.Matrix([[0,(a-b)*w],[det*(a-b)*w,0]]))==s.zeros(2)
        d=D-x*s.eye(2)
        assert s.simplify(d.inv()*U*d-U-d.inv()*(U*D-D*U))==s.zeros(2)
    ex=s.exp(-x*x/2)
    J=[s.sqrt(s.pi/2)*s.erf(x/s.sqrt(2)),-ex]
    for k in range(2,6):J.append((k-1)*J[k-2]-x**(k-1)*ex)
    for k,y in enumerate(J):assert s.simplify(s.diff(y,x)-x**k*ex)==0
    print('algebra: signed width, secant, both orthogonal branches, source sign, LS, PV, dual, Gaussian PASS')
    return np.array(O,float)
def loops():
    from scipy.integrate import quad_vec
    a=np.array([1.870,1.865,1.870,2.01026,2.01026,2.01026])
    b=a.copy();b[2]=2.010
    r=p_cm(4.23,a,b)**2
    ell=np.array([1,1,1,1,1,3])
    cut=np.array([1.,1.,1.,.7,.7,.7])
    # Work in momentum, using a cancellation-free expression for s(p)-s(0).
    def density(p):
        m=np.hypot(p,a);n=np.hypot(p,b);d=(m+n)**2
        step=p*p*(1/(m+a)+1/(n+b))*(m+n+a+b)
        ds=2*p*d/(m*n)
        return ds/step*(p*p/r)**(ell+.5)*np.exp((r-p*p)/cut**2)/np.pi
    c=quad_vec(density,0,1,epsabs=5e-14,epsrel=1e-13)[0]
    l0=(.49/r)**(.5*ell+.25)*np.exp(.5*r/cut**2)
    d=np.load(data/'contacts.npz')
    D=np.load(data/'screen.npz')
    assert np.max(abs(l0-D['leading']))<1e-13
    for case in ('7','13'):
        L=d[case+'_L']
        assert np.max(abs(c-L*L))<1.e-13
        e=d[case+'_E'][:,None]**2
        def fun(p):
            return density(p)*(e-(a+b)**2)/((np.hypot(p,a)+np.hypot(p,b))**2-e)
        G=quad_vec(fun,0,np.inf,epsabs=1.e-13,epsrel=1.e-13)[0]/c
        error=np.max(abs(G-np.diagonal(d[case+'_G'],axis1=1,axis2=2)))
        assert error<2e-11 and G.imag.min()>0
        report('momentum_loop_'+case,threshold_max=np.max(abs(c-L*L)),
               G_max=error,minimum_ImG=G.imag.min())
def amplitudes():
    d=np.load(data/'contacts.npz')
    for i in ('7','13'):
        A,B,D,C,Cp,h,L,E,G=[d[i+'_'+k] for k in ('A','B','D','C','Cp','shift','L','E','G')]
        Delta=np.diag(h)
        U=np.eye(6)+C@Delta
        err=max(np.max(abs(X)) for X in (U@B-A,C-Cp-C@Delta@Cp, C-C.T,Cp-Cp.T,
                A.T@Delta@B,(np.eye(6)-Cp@Delta)@U-np.eye(6)))
        assert err<2e-12
        # Evaluate in raw coordinates using transposed systems for T.
        Tdiff=[];Fdiff=[];negative=[]
        for y,W in zip(E,G):
            def matrices(V,H,Q):
                V=V/L[:,None];H=H/np.outer(L,L);Q=Q*np.outer(L,L)
                P=V/np.diag(D-20*y*np.eye(2))
                K=H+P@V.T
                T=np.linalg.solve(np.eye(6)-K.T@Q.T,K.T).T
                F=P+T@Q@P
                return T*np.outer(L,L),F*L[:,None]
            t,f=matrices(A,C,W)
            s,g=matrices(B,Cp,W+Delta)
            Tdiff.append(np.max(abs(t-s)));Fdiff.append(np.max(abs(f-g)))
            negative.append(np.max(abs(t-matrices(B,Cp,W+1.01*Delta)[0])))
        assert max(Tdiff+Fdiff)<1.e-13 and min(negative)>8e-5
        report('raw_contact_'+i,contact_max=err,T=max(Tdiff),F=max(Fdiff),shift_control_min=min(negative))
def projection(O):
    # Direct substitution of both fitted sources and three equivalent quadratic forms.
    d=np.load(data/'real.npz');b=np.load(data/'response.npz')
    E,H,R,V=[d[k] for k in ('e','T','R','V')]
    p=d['weight']/sum(d['weight']);I=[];cost=[]
    ix=[4,6,7,8]
    assert np.max(abs(O-b['rotation']))<5e-15
    overlap=sum(np.min(abs(E[:,None]-b['e']),axis=1)<1e-13)
    assert overlap==56
    vv=V[6:9]
    z=np.cross(*vv.T);z/=norm(z)
    dp=-V[4]@np.linalg.pinv(vv)
    P=np.array([np.r_[0,z],np.r_[1,dp]/np.hypot(1,norm(dp))])
    assert norm(P@P.T-np.eye(2))+norm(P@V[ix])<1.e-14
    assert np.max(abs(P-np.array([[0,.917903,.207451,.338257],[.996274,.029700,.000609,-.080967]])))<5.01e-7
    u=(E-4.1112)/.060
    Ht=H[:,ix,ix].imag
    ell=1/np.sqrt(np.pi*Ht)
    err=[]
    x=(E-4.1112)/.0015
    for info in rows('pair')[-3:-1]:
        row,=[m for m in rows('parameters') if 'refine_{alt}_{tau}_{seed}'.format(**m)==info['name']]
        a=np.array(json.loads(row['x']))
        S=np.zeros((len(E),14));S[:,ix]=np.stack([1+0*u,u,u*u],axis=1)@a[2:-1].reshape(3,4)
        S[:,-2:]=a[:2]
        A=np.zeros((len(E),14,14),complex);A[:,:12,:12]=H;A[:,12:,:12]=-R.T;A[:,:12,12:]=-R
        A[:,12:,12:]=E[:,None,None]*np.eye(2)-np.diag([4.110,4.051])
        f=np.linalg.solve(A,S[...,None])[:,:12,0]
        g=(H@f[...,None])[:,:,0][:,ix]
        vvhel=(ell[:,1:]*g[:,1:])@O.T
        weight=(z/ell[:,1:])@O.T
        interferences=(vvhel[:,:,None]*vvhel[:,None,:].conj()).real
        I.append(abs(g[:,1:]@z)**2)
        err.append(np.max(abs(I[-1]-np.einsum('ni,nij,nj->n',weight,interferences,weight))))
        rate=abs(ell*g)**2
        F=p@np.sum(rate*np.pi/Ht,axis=1)
        assert abs(F-p@np.sum(abs(f[:,ix])**2,axis=1))<1e-12
        cost.append(1e-6*F)
        assert abs(np.sqrt(cost[-1])-float(info['cost']))<5e-15
    assert max(err)<1.e-11
    J=np.array(I)/np.array(cost)[:,None]
    t=rows('critical')[-1]
    lam=np.array(json.loads(t['lam']));w=-lam/(1-lam)
    lower=np.sqrt(min(J@(w*p)))
    a,b,c,d,e=json.loads(t['poly']);poly=a+(b+1j*d)*x+(c+1j*e)*x*x
    q=float(t['tB']);upper=norm(np.sqrt(p)*(np.sqrt((1-q)*J[0]+q*J[1])-abs(poly)))
    assert .0543321<lower<=upper<.0543323
    report('angular',max_bilinear_error=max(err),coincident_energies=overlap,lower_MeV=lower,upper_MeV=upper)
if __name__=='__main__':
    O=algebra()
    partitions()
    loops()
    amplitudes()
    projection(O)
    continuum()
