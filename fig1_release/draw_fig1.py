"""Plot Fig. 1 from data/motivation_simulation.npz; writes figures/motivation.pdf."""
from pathlib import Path
import json
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import SymLogNorm

ROOT = Path(__file__).resolve().parent


def configure_style(font_files=()):
    """Use Times New Roman when available; explicitly report a portable fallback."""
    for filename in font_files:
        fm.fontManager.addfont(str(Path(filename).resolve()))
    chosen = None
    for name in ['Times New Roman', 'Liberation Serif', 'DejaVu Serif']:
        try:
            fm.findfont(fm.FontProperties(family=name), fallback_to_default=False)
            chosen = name
            break
        except ValueError:
            continue
    if chosen != 'Times New Roman':
        warnings.warn(f'Times New Roman is unavailable; using {chosen}. '
                      'Install it to match the paper.', stacklevel=2)
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': [chosen], 'mathtext.fontset': 'stix',
        'axes.linewidth': 1.2, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    return chosen


def main():
    configure_style()
    (ROOT/'figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9.1,'axes.labelsize':9.1,'xtick.labelsize':9.1,'ytick.labelsize':9.1})
    z=np.load(ROOT/'data/motivation_simulation.npz',allow_pickle=False)
    meta=json.loads((ROOT/'data/motivation_metadata.json').read_text(encoding='utf8'))
    fig=plt.figure(figsize=(3.38,3.0))
    ax=fig.add_axes([.18,.16,.765,.79])
    colors=['#D97732','#2166AC']
    summaries=[]
    for m,label in enumerate(['Full-band','Coarse']):
        values=z['drift'][0,m]
        avg=values.mean(axis=0)
        ci=1.96*values.std(axis=0,ddof=1)/np.sqrt(values.shape[0])
        lo=np.maximum(0,avg-ci);hi=avg+ci
        summaries.append((avg,lo,hi))
        ax.fill_between(z['gamma'],lo,hi,color=colors[m],alpha=.4,lw=0)
        ax.plot(z['gamma'],lo,color=colors[m],lw=.35)
        ax.plot(z['gamma'],hi,color=colors[m],lw=.35)
        ax.plot(z['gamma'],avg,color=colors[m],lw=.85,label=label)
    ax.set(xlim=(0,1.5),ylim=(0,.88),xticks=[0,.75,1.5],yticks=np.arange(0,.81,.2))
    ax.set_xlabel('Perturbation strength (RMS)',labelpad=3)
    ax.set_ylabel('Relative attention change',labelpad=3)
    ax.spines[['top','right']].set_visible(False)
    for s in ax.spines.values():s.set_linewidth(.5);s.set_color('#9BA7B2')
    ax.tick_params(length=2,width=.5,pad=2)
    ax.grid(axis='y',color='#E8EDF1',lw=.35)
    ax.set_axisbelow(True)
    ax.legend(loc='upper left',frameon=False,handlelength=1.3,fontsize=9.1,borderaxespad=.2)
    inset=fig.add_axes([.29,.61,.26,.18],facecolor='white')
    avg,lo,hi=summaries[1]
    inset.fill_between(z['gamma'],lo,hi,color=colors[1],alpha=.4,lw=0)
    inset.plot(z['gamma'],avg,color=colors[1],lw=.75)
    inset.plot(z['gamma'],lo,color=colors[1],lw=.35)
    inset.plot(z['gamma'],hi,color=colors[1],lw=.35)
    inset.set(xlim=(0,1.5),ylim=(0,.035),xticks=[0,1.5],yticks=[0,.03])
    inset.set_xticklabels(['0','1.5']);inset.set_yticklabels(['0','.03'])
    inset.tick_params(length=1.5,width=.4,pad=1,labelsize=9.1)
    inset.set_title('Coarse (zoom)',fontsize=9.1,pad=2,color=colors[1])
    for spine in inset.spines.values():spine.set_color('#96A6B5');spine.set_linewidth(.5)
    norm=SymLogNorm(linthresh=1e-4,linscale=1,vmin=0,vmax=.2,base=10)
    # Both maps use the saved arrays and a single shared normalization.
    for m,(y,label) in enumerate([(.435,'Full-band'),(.205,'Coarse')]):
        h=fig.add_axes([.77,y,.17,.1915],facecolor='white')
        mesh=h.pcolormesh(np.arange(7),np.arange(7),z['attention_change'][m],
                         cmap='Blues',norm=norm,edgecolors='white',linewidth=.2,rasterized=False)
        h.set_aspect('equal');h.set_ylim(6,0);h.set_xticks([]);h.set_yticks([])
        for s in h.spines.values():s.set_visible(False)
        h.set_title(label,fontsize=9.1,color=colors[m],pad=1)
    cb=fig.add_axes([.695,.205,.015,.34])
    colorbar=fig.colorbar(mesh,cax=cb,orientation='vertical',ticks=[0,1e-3,.2])
    colorbar.set_ticklabels(['0',r'$10^{-3}$','.2'])
    colorbar.minorticks_off();colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor('face')
    cb.yaxis.set_ticks_position('left')
    cb.tick_params(length=1.5,width=.4,pad=1,labelsize=9.1)
    fig.savefig(ROOT/'figures/motivation.pdf')
    plt.close(fig)
    report={'replicates':meta['replicates'],'matrix_semantics':'absolute attention CHANGE, not raw attention',
            'source':'data/motivation_simulation.npz','fast_perturbation_curves':True,
            'shared_symlog':{'linthresh':1e-4,'vmin':0,'vmax':.2},
            'matrix_maxima':z['attention_change'].max(axis=(1,2)).tolist()}
    (ROOT/'figures/motivation.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(ROOT/'figures/motivation.pdf')

if __name__=='__main__':main()
