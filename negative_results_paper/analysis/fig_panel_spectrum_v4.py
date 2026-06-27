"""Keystone figure on df_final_v4: 44-panel MP spectrum + 44-vs-47 effective-rank contrast."""
import os
from pathlib import Path
import numpy as np, pandas as pd, json
import matplotlib; matplotlib.use("Agg")
import paperstyle as ps; import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
FIGD = ROOT / "negative_results_paper/figures"
ORIG44 = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
          '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
          '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
          '8wty','8xvk','8yn3','9eo4','V1A']
NEW3 = ['8pm6','6itm','9fzj']

def spec(X):
    X = X.clip(upper=0); X = X.fillna(X.mean())
    N,P = X.shape; q=P/N; lp=(1+np.sqrt(q))**2; lm=(1-np.sqrt(q))**2
    Z=(X-X.mean())/X.std(ddof=1); C=(Z.values.T@Z.values)/(N-1)
    ev=np.linalg.eigvalsh(C)[::-1]; tot=ev.sum()
    return dict(ev=ev,q=q,lp=lp,lm=lm,N=N,P=P,pc1=ev[0]/tot,nsig=int((ev>lp).sum()),
                effrank=tot**2/(ev**2).sum(),sigvar=ev[ev>lp].sum()/tot)

df = pd.read_csv(ROOT/"df_final_v4.csv", usecols=ORIG44+NEW3)
s44 = spec(df[ORIG44].apply(pd.to_numeric,errors="coerce").copy())
s47 = spec(df[ORIG44+NEW3].apply(pd.to_numeric,errors="coerce").copy())

fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1.55,1]})
ev=s44["ev"]
a1.hist(ev,bins=60,color=ps.TEAL,edgecolor="white",lw=.4,alpha=.85)
a1.axvspan(s44["lm"],s44["lp"],color=ps.CLAY,alpha=.16,label=f"MP band [{s44['lm']:.2f}, {s44['lp']:.2f}]")
a1.axvline(s44["lp"],color=ps.CLAY,lw=1.2,ls="--")
a1.set_xlabel("eigenvalue $\\lambda$"); a1.set_ylabel("count")
ps.polish(a1, title="44-antitarget docking panel (Nikitin et al.)",
          subtitle=f"N={s44['N']}, P=44, q={s44['q']:.4f}")
a1.annotate(f"{s44['nsig']} signal modes > $\\lambda_+$ ({s44['sigvar']*100:.0f}% var)\n"
            f"PC1 = {s44['pc1']*100:.1f}% (= mean docking)\n"
            f"effective rank = {s44['effrank']:.2f}",
            xy=(.40,.60),xycoords="axes fraction",fontsize=9.5,color=ps.INK,
            bbox=dict(boxstyle="round,pad=0.5",fc="white",ec=ps.FAINT,lw=1))
a1.legend(loc="upper right")

# contrast bar: effective rank 44 vs 47
bars=a2.bar([0,1],[s44["effrank"],s47["effrank"]],color=[ps.TEAL,ps.SLATE],width=.6)
ps.soft_bars(bars)
a2.set_xticks([0,1]); a2.set_xticklabels(["44 panel\n(original)","47 panel\n(+BSEP,FXR,PXR)"])
a2.set_ylabel("effective rank (participation)")
a2.set_ylim(0,3); a2.axhline(2,color=ps.MUTED,ls=":",lw=1)
for b,v in zip(bars,[s44["effrank"],s47["effrank"]]):
    a2.text(b.get_x()+b.get_width()/2,v+.05,f"{v:.2f}",ha="center",fontsize=10,fontweight="bold",color=ps.INK)
ps.polish(a2, title="Adding 3 hepatic targets",
          subtitle="does not add a dimension")
fig.tight_layout(); fig.savefig(FIGD/"rmt_docking_panel_spectrum.png",dpi=300)
fig.savefig(FIGD/"rmt_docking_panel_spectrum.pdf")
print("44:",json.dumps({k:round(float(v),3) for k,v in s44.items() if k!='ev'}))
print("47:",json.dumps({k:round(float(v),3) for k,v in s47.items() if k!='ev'}))
print("WROTE",FIGD/"rmt_docking_panel_spectrum.png")
