"""그림: 지폐 진위 데이터(OpenML 1462)에서 깊이 3 CART와 LLDT 트리 비교. 실행: PYTHONPATH=src python scripts/fig_cart_vs_lldt.py"""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams['font.family']='AppleGothic'; plt.rcParams['axes.unicode_minus']=False
from aspt.spt import CART, ASPT_LLDT
from aspt_bench.datasets import load_dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
d=load_dataset('oml_1462'); X=d.X.to_numpy(float); y=d.y; names=['V1','V2','V3','V4']
DEP=3
LP=dict(p_max=0.0,alpha=0.8,epsilon=1e-6,parent_k=3,lldt_alpha=1.0,gain_tol=1e-12,use_lookahead=True,stop_zero_gain=False)
mk={'CART':lambda: CART(max_depth=DEP,min_samples_leaf=2,min_samples_split=2),
    'LLDT':lambda: ASPT_LLDT(max_depth=DEP,min_samples_leaf=2,min_samples_split=2,random_state=0,**LP)}
cv={}
for k,f in mk.items():
    s=[]
    for seed in [42,123,2026]:
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y):
            s.append(f1_score(y[te],f().fit(X[tr],y[tr]).predict(X[te]),average='macro'))
    cv[k]=np.mean(s)
print(cv)
def count(node,idx,depth,out,leaves):
    c=np.bincount(y[idx],minlength=2)
    if node['is_leaf']:
        leaves.append(None); out.append(dict(leaf=True,n=len(idx),c=c,depth=depth,x=len(leaves)-1)); return out[-1]
    j,t=node['feature'],node['threshold']; L=idx[X[idx,j]<t]; R=idx[X[idx,j]>=t]
    me=dict(leaf=False,n=len(idx),c=c,depth=depth,label=f"{names[j]} < {t:.2f}")
    a=count(node['left'],L,depth+1,out,leaves); b=count(node['right'],R,depth+1,out,leaves)
    me['x']=(a['x']+b['x'])/2; me['kids']=(a,b); out.append(me); return me
fig,axes=plt.subplots(1,2,figsize=(13,4.4))
for ax,(k,f) in zip(axes,mk.items()):
    m=f().fit(X,y); out=[]; leaves=[]; root=count(m.tree_,np.arange(len(y)),0,out,leaves)
    nl=len(leaves); err=sum(min(o['c']) for o in out if o['leaf'])
    def draw(o):
        xx=o['x']/(nl-1) if nl>1 else .5; yy=1-o['depth']/DEP
        if not o['leaf']:
            for ch in o['kids']:
                cx=ch['x']/(nl-1); cy=1-ch['depth']/DEP; ax.plot([xx,cx],[yy,cy],color='#999',lw=1,zorder=1); draw(ch)
            fc='#e8eef7' if o['depth'] else ('#ffe2b8' if k=='LLDT' else '#d9e4f2')
            ax.text(xx,yy,f"{o['label']}\nn={o['n']}",ha='center',va='center',fontsize=8.5,family='DejaVu Sans',bbox=dict(boxstyle='round,pad=0.3',fc=fc,ec='#555'),zorder=2)
        else:
            maj=int(np.argmax(o['c'])); pur=o['c'][maj]/o['n']
            ax.text(xx,yy,f"n={o['n']}\nC{maj+1} {pur:.0%}",ha='center',va='center',fontsize=7.5,family='DejaVu Sans',bbox=dict(boxstyle='round,pad=0.25',fc=['#f6d6d6','#d6eed6'][maj],ec='#777'),zorder=2)
    draw(root)
    ax.set_xlim(-0.08,1.08); ax.set_ylim(-0.15,1.12); ax.axis('off')
    ax.set_title(f"{k}  (잎 {nl}개, 학습 오분류 {err}개, 교차검증 Macro-F1 {cv[k]:.3f})",fontsize=10)
plt.tight_layout(); plt.savefig('docs/analysis/tree_compare/fig5_cart_vs_lldt.png',dpi=200)
