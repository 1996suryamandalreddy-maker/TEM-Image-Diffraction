"""Render the ctf-000 lens sensitivity study after python prepare.py."""
import sys,csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from temctf import config,datasets
from temctf.physics import polar_to_cart
from temctf.twin import poisson_deviance_per_px
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
out=root/'figures'/'lens'
out.mkdir(parents=True,exist_ok=True)
with config.CASES_CSV.open() as f: case=next(t for t in csv.DictReader(f) if t['case']=='ctf-000')
with (root/'local_predictions/report_hybrid_v3_v3_pooled.csv').open() as f:r=next(t for t in csv.DictReader(f) if t['case']=='ctf-000')
y=np.load(config.DATA/case['file'])['image'].astype(float)
F=datasets.field('ch_0_0')
F.set_mtf(0,0,0)
df,A,ang,tx,ty=[float(r[k]) for k in ['defocus_nm','astigmatism_nm','astigmatism_deg','fit_shift_x_A','fit_shift_y_A']]
def score(d,a):
    im=F.image(df+d,*polar_to_cart(A,ang+a),tx,ty)
    return poisson_deviance_per_px(im,y)
ink='#071e35'
teal='#006f69'
cm=LinearSegmentedColormap.from_list('power',[ink,'#09596D','#17a89b','#9ef1db','#fff5c2'])
plt.rcParams.update({'font.size':13,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False})
def power(d,a):
    k=np.linspace(-.39,.39,601)
    x,z=np.meshgrid(k,k)
    k2=x*x+z*z
    effective=df+d+A*np.cos(2*(np.arctan2(z,x)-np.deg2rad(ang+a)))
    chi=np.pi*F.lam*k2*10*effective+.5*np.pi*F.Cs*F.lam**3*k2**2
    return np.sin(chi)**2
fig,axes=plt.subplots(1,3,figsize=(12,4.95))
fig.subplots_adjust(left=.02,right=.98,top=.80,bottom=.15,wspace=.08)
for i,(ax,(d,a,t)) in enumerate(zip(axes,[(0,0,'Fitted lens'),(5,0,'Defocus +5 nm'),(0,45,'Axis +45°')])):
    p=power(d,a)
    plt.imsave(out/f'ctf{i}.png',p,cmap=cm,vmin=0,vmax=1)
    ax.imshow(p,cmap=cm)
    ax.axis('off')
    ax.set_title(t,pad=12,weight='bold',fontsize=16)
    v=score(d,a)
    print(t,v,flush=True)
    ax.text(.5,-.12,f'{v:.3f} per pixel',transform=ax.transAxes,ha='center',color=teal if not i else ink,weight='bold',fontsize=15)
fig.text(.5,.948,'Predicted lens transfer power for ctf-000',ha='center',weight='bold',fontsize=18)
fig.text(.5,.022,'Poisson deviance on the full image. Lower is better.',ha='center',fontsize=12)
fig.savefig(out/'settings.png',dpi=152)
xx=np.linspace(-10,10,61);yy=np.linspace(-45,45,61)
Z=np.array([[score(x,a) for x in xx] for a in yy])
assert np.unravel_index(Z.argmin(),Z.shape)==(30,30)
fig,ax=plt.subplots(figsize=(6.9,5.4))
fig.subplots_adjust(left=.15,bottom=.18,right=.96,top=.88)
ax.contourf(xx,yy,Z,levels=np.linspace(1,np.ceil(Z.max()),45),cmap=cm.reversed())
ax.plot(0,0,'o',ms=10,mfc=ink,mec='white',mew=1.2)
ax.annotate('Best fit',xy=(0,0),xytext=(-7.3,22),weight='bold',fontsize=16,color='white',arrowprops=dict(arrowstyle='->',lw=2,color='white'))
ax.set(xticks=[-10,-5,0,5,10],yticks=[-45,-30,-15,0,15,30,45],xlabel='Change in defocus (nm)',ylabel='Change in axis angle (°)')
ax.set_title('Lighter colors indicate a closer fit',pad=12,fontsize=16,weight='bold')
fig.savefig(out/'minimum.png',dpi=165)
