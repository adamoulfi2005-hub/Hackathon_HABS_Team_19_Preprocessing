"""Tous les chiffres du rapport final (écarts appariés, IC bootstrap de evaluate_v21.bootstrap_ci, graine 0).
Usage : python stats_rapport.py   (après analyse_rapport.py et analyse_rapport.py --corrige)
        -> results/rapport/chiffres_rapport.txt
"""
import json

import pandas as pd

import evaluate_v21 as ev
def load(d):
    p=pd.read_csv(f'{d}/par_participant.csv'); p['nettoyage']=p.nettoyage.astype(str); return p
R=load('results/rapport'); C=load('results/rapport_corrige')
low=json.load(open('results/rapport/lowneg.json'))
heavy=set(low['50'])
def diff(p,net,meth,col='sens_fenetre',sub=None,ref='M0 seuil unique'):
    x=p[p.nettoyage==net]
    a=x[x.method==meth].set_index('participant_id')[col]; b=x[x.method==ref].set_index('participant_id')[col]
    common=a.index.intersection(b.index)
    if sub is not None: common=[i for i in common if sub(i)]
    d=(a.loc[common]-b.loc[common])
    m,lo,hi=ev.bootstrap_ci(d)
    return f"{100*m:+.1f} [{100*lo:+.1f} ; {100*hi:+.1f}] n={d.notna().sum()}"
def lvl(p,net,meth,col):
    x=p[(p.nettoyage==net)&(p.method==meth)][col]; return f"{100*x.mean():.1f}"
out=[]
def P(*a): out.append(' '.join(str(x) for x in a))
for name,p in [('ORIGINAL',R),('CORRIGE',C)]:
    P('=====',name)
    for net in ['sans','35','50','75']:
        P('-- nettoyage',net)
        for meth in ['M0 fixe 100 µV','M0 seuil unique']+[f'A {d} s par électrode' for d in (5,10,20,30,60)]+[f'A {d} s global' for d in (30,60)]+[f'B {d} s {j} par électrode' for d in (10,30) for j in ('même jour','autre jour')]+['A propre 30 s global','A propre 30 s par électrode','A propre 60 s global','A propre 60 s par électrode']:
            P(f"{meth:32s} sens {lvl(p,net,meth,'sens_fenetre'):>5} fa {lvl(p,net,meth,'fp_fenetre'):>5} | diff {diff(p,net,meth)} | essai sens {lvl(p,net,meth,'sens_essai')} fa {lvl(p,net,meth,'fp_essai')} diff {diff(p,net,meth,'sens_essai')}")
    P('-- groupes (nettoyage 50)')
    for meth in ['A 30 s par électrode','A 60 s par électrode','A propre 30 s par électrode','A propre 60 s par électrode','A propre 60 s global']:
        P(f"{meth:32s} propre {diff(p,'50',meth,sub=lambda i:i not in heavy)} | clignent {diff(p,'50',meth,sub=lambda i:i in heavy)}")
    for net in ['35','75']:
        h=set(low[net])
        P(f"groupes nettoyage {net}: tous {diff(p,net,'A 30 s par électrode')} propre {diff(p,net,'A 30 s par électrode',sub=lambda i:i not in h)} clignent {diff(p,net,'A 30 s par électrode',sub=lambda i:i in h)} (n clignent {len(h)})")
    # absolute by group
    for g,f in [('propre',lambda i:i not in heavy),('clignent',lambda i:i in heavy)]:
        x=p[p.nettoyage=='50']
        s=' '.join(f"{m}:{100*x[(x.method==m)&x.participant_id.map(f)].sens_fenetre.mean():.1f}" for m in ['M0 seuil unique','A 30 s par électrode','A propre 60 s par électrode'])
        P('abs',g,s)
open('results/rapport/chiffres_rapport.txt','w').write('\n'.join(out)); print('\n'.join(out))
