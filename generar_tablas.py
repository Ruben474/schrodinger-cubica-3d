"""Rebuild tables and the paired plot from the archived result CSV files."""
import csv
from pathlib import Path
import statistics as st
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
data=root/'datos'
experiments=[('A','Local',5),('A','Colab',5),('B','Local',10),('B','Colab',10)]
def read(file):
    with (data/file).open() as f:
        return list(csv.DictReader(f))
def get(case,env):
    return read(f'caso_{case}_{env.lower()}.csv')
def vals(rows,m,k):
    return [float(r[k]) for r in rows if r['metodo']==m]
def avg(rows,m,k):
    return st.mean(vals(rows,m,k))
primary=['| Case | Platform | Budget (s) | Vanilla (%) | Hybrid (%) | Reduction (%) | Wins |',
         '|:--|:--|--:|--:|--:|--:|--:|']
secondary=['| Case | Environment | Final error, V / H (%) | Density error, V / H (%) | Mass drift, V / H (%) | Label time (s) |',
           '|:--|:--|--:|--:|--:|--:|']
paired=['| Case | Environment | Seed | Vanilla (%) | Hybrid (%) | H − V (pp) |','|:--|:--|--:|--:|--:|--:|']
fig,axes=plt.subplots(2,2,figsize=(8.2,5),layout='constrained')
for (case,env,seconds),ax in zip(experiments,axes.flat,strict=True):
    rows=get(case,env)
    groups={(int(r['semilla']),r['metodo']):r for r in rows}
    assert len(rows)==len(groups)==10
    a,b=[[100*float(groups[s,m]['E2_Q']) for s in range(101,106)] for m in ('pura','hibrida')]
    wins=sum(y<x for x,y in zip(a,b))
    primary.append(f'| {case} | {env} | {seconds} | {st.mean(a):.2f} ± {st.stdev(a):.2f} | {st.mean(b):.2f} ± {st.stdev(b):.2f} | {100*(1-st.mean(b)/st.mean(a)):.1f} | {wins}/5 |')
    v=[' / '.join(f'{100*avg(rows,m,k):.2f}' for m in ('pura','hibrida'))
        for k in ('E2_final','E2_densidad','deriva_masa_muestreada')]
    secondary.append(f'| {case} | {env} | '+ ' | '.join(v)+f" | {avg(rows,'hibrida','segundos_datos'):.3f} |")
    for seed,(x,y) in enumerate(zip(a,b),101):
        paired.append(f'| {case} | {env} | {seed} | {x:.2f} | {y:.2f} | {y-x:+.2f} |')
        ax.plot([0,1],[x,y],'o-',lw=1.15,markersize=3.8,alpha=.8)
    ax.set(title=f'Case {case}, {env}, {seconds} s',xticks=[0,1],
           xticklabels=['Vanilla','Hybrid'],xlim=(-.25,1.25),ylim=(0,60),ylabel='Relative field error (%)')
    ax.grid(axis='y',alpha=.25)
fig.savefig(root/'errores_emparejados.png',dpi=225)
factorial=['| CPU environment | Curriculum | Precision | Field error (%) | Mass drift (%) | Physics updates |','|:--|:--|:--|--:|--:|--:|']
for env in ('Local','Colab'):
  rows=read(f'ablacion_{env.lower()}.csv')
  assert len(rows)==12
  for c in ('0','1'):
    for p in ('FP32','BF16/FP32'):
      g=[r for r in rows if r['curriculo']==c and r['precision']==p]
      assert len(g)==3
      a,b,k=[st.mean(float(r[x]) for r in g) for x in ('E2_Q','deriva_masa_muestreada','pasos_fisica')]
      factorial.append(f'| {env} | {"Yes" if c=="1" else "No"} | {p} | {a*100:.2f} | {b*100:.2f} | {k:.1f} |')

text=(root/'manuscrito_base.md').read_text()
for marker,table in [('SUMMARY',primary),('SECONDARY',secondary),('PAIRED',paired),('FACTORIAL',factorial)]:
    text=text.replace('@@'+marker+'@@','\n'.join(table))
(root/'manuscrito.md').write_text(text)
