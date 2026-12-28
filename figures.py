"""Figures use only the stored cells, root records and analytic witnesses."""
from physics import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'axes.linewidth':.65,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.frameon':False,'axes.titlelocation':'left','axes.titlesize':10,'mathtext.fontset':'dejavusans'})
out=Path('figures');out.mkdir(exist_ok=True)
blue='#15588b';red='#bd471c';green='#087464';gray='#36424b'
def save(f,k):
 f.savefig(out/(k+'.pdf'),metadata={'CreationDate':None,'ModDate':None},bbox_inches='tight',pad_inches=.04)
 plt.close(f)
def style(ax):
 ax.set_axisbelow(True);ax.grid(axis='y',color='#dae2e6',lw=.5)
def roots():
 r=old(27,'roots');f,ax=plt.subplots(figsize=(6.6,3.1))
 ax.axvline(0,color='0.45',ls=':',lw=.9)
 kind={'rotation':('o',blue),'reflection':('^',green),'fixed':('s',red)}
 for t in r:
  x=100*float(t['x']);i=int(t['id']);k=t['branch']
  y=2*int(t['scheme']=='legacy')+int(t['kind']=='old')
  # Separate labels vertically in crowded rows. Abscissae are unchanged.
  off={2:.21,4:-.21,10:-.21,11:.21,7:-.21,13:-.21}.get(i,0)
  m,c=kind[k];ax.scatter(x,y+off,s=37,marker=m,color=c,zorder=3)
  ax.annotate(str(i),(x,y+off),xytext=(0,6 if off>=0 else -12),textcoords='offset points',ha='center',color=c,fontsize=8,fontweight='bold' if i in [7,13] else 'normal')
 ax.set(yticks=range(4),yticklabels=['Projected, 4.110','Projected, 4.174','Direct, 4.110','Direct, 4.173'],ylim=(-.62,3.73),xlim=(-5.35,5.35),xticks=range(-5,6),xlabel=r'Trial deformation $100x$')
 style(ax)
 ax.legend(handles=[Line2D([],[],marker=m,ls='',color=c,label=k.capitalize()) for k,(m,c) in kind.items()],ncol=3,loc='lower center',bbox_to_anchor=(.5,1.0))
 save(f,'roots')
def contact():
 d=np.load('data/contacts.npz')
 f,axs=plt.subplots(1,4,figsize=(7.1,2.25))
 lim=max(np.max(abs(d[j+'_'+k])) for j in ['7','13'] for k in ['C','Cp'])
 for i,ax in enumerate(axs):
  j=['7','13'][i//2];k=['C','Cp'][i%2]
  u=ax.imshow(d[j+'_'+k],cmap='RdBu_r',vmin=-lim,vmax=lim)
  ax.set(xticks=range(6),xticklabels=range(1,7),yticks=range(6) if i==0 else [],yticklabels=range(1,7) if i==0 else [])
  ax.set_title('Case '+j+'    '+[r'$\widehat C$',r"$\widehat C^\prime$"][i%2],fontsize=9)
  ax.tick_params(length=0,pad=3)
  ax.axvline(4.5,color=gray,lw=.7);ax.axhline(4.5,color=gray,lw=.7)
 f.colorbar(u,ax=axs,shrink=.68,pad=.03,aspect=13)
 save(f,'contacts')
def calibration(r):
 f,axs=plt.subplots(2,2,figsize=(6.8,4.45),sharex=True,layout='constrained')
 E,y,err=measurements()
 for ax,k in zip(axs.flat,['PP+','TT','TL','LL']):
  use=np.array([t['obs']==k for t in old(25,'rates')]);x=E[use]*1000
  style(ax)
  ax.errorbar(x,y[use],yerr=err[use],fmt='o',color=gray,ms=3.5,lw=1,capsize=2,label='Published')
  for j,(pred,_,_) in enumerate(r):
   ax.plot(x,pred[use],['s','x'][j],ms=5,mfc='none',mew=1.05,color=[blue,red][j],label=['Fit A','Fit B'][j])
  ax.set_title(('BESIII   '+r'$D^+D^-$') if k=='PP+' else 'Belle   '+r'$D^{*+}D^{*-}$   '+k)
  ax.set_xlim(4086,4134)
  ax.set_xticks([4090,4100,4110,4120,4130])
 axs[0,0].legend(loc='upper right',handlelength=.85,fontsize=7.6)
 for ax in axs[:,0]:ax.set_ylabel('Cross section [nb]')
 for ax in axs[1]:ax.set_xlabel(r'$E$ [MeV]')
 save(f,'calibration')
def uniform(e,p,r):
 f,axs=plt.subplots(1,2,figsize=(7.05,2.78),layout='constrained')
 ax=axs[0];x=1000*(e-4.1112)
 for j,(_,I,c) in enumerate(r):
  ax.plot(x,I,color=[blue,red][j],label=['A','B'][j],lw=1.75,ls=['-','--'][j])
 ax.axvspan(-1.5,1.5,color=gray,alpha=.095)
 ax.set(xlabel=r'$E-4111.2$ [MeV]',ylabel=r'Projected intensity $I$ [model units]',xlim=(-12,12),ylim=(-.6,20),xticks=[-12,-6,0,6,12])
 ax.legend(ncol=2,loc='upper right')
 ax.set_title('(a)  Unmeasured projection')
 ax=axs[1];t=old(27,'pair')[-3:]
 xx=[0,.5,1];yy=[1e6*(float(t[i]['Dupper'])**2-float(t[i]['cost'])**2) for i in (0,2,1)]
 ax.axhline(0,color='0.35',lw=1)
 ax.plot(xx,yy,ls='--',lw=1,color='0.42')
 for u,v,col in zip(xx,yy,[blue,green,red]):
  ax.scatter([u],[v],s=28,c=col,zorder=3)
  ax.text(u,v+1.4,'%.2f'%v,ha='center',color=col,bbox={'facecolor':'white','edgecolor':'none','pad':0.7})
 ax.set(xlim=(-.135,1.135),ylim=(-7,20),xticks=xx,xticklabels=['0  (A)','0.5','1  (B)'],xlabel='Weight on B in the intensity mixture',ylabel=r'$10^6 (D_2^2-c)$')
 ax.set_title(r'(b)  Margin at $\kappa=1$ MeV')
 for ax in axs:style(ax)
 save(f,'uniform')
if __name__=='__main__':
 roots();contact();e,p,r=study();calibration(r);uniform(e,p,r)
