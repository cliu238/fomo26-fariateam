import json,urllib.request
RAW='/private/tmp/claude-501/-Users-eric-projects6-fomo2026/78479804-e971-4ecc-b40f-d3b623ae70aa/scratchpad/lb/raw_20260803.json'
D=json.load(open(RAW))
tok=[l.split('=',1)[1].strip().strip('"\'') for l in open('<repo-root>/.env') if l.startswith('SYNAPSE_AUTH_TOKEN')][0]
H={'Authorization':'Bearer '+tok}
_n={}
def team(t):
    if t not in _n:
        try:
            r=urllib.request.Request(f'https://repo-prod.prod.sagebase.org/repo/v1/team/{t}',headers=H)
            _n[t]=json.load(urllib.request.urlopen(r)).get('name',t)
        except Exception: _n[t]=str(t)
    return _n[t]
US='3591694'
# task -> (table key, [(metric, higher_is_better)])
TASKS={
 'T1':('T1',[('AUROC',True)],0.10),
 'T2':('T2',[('DSC',True),('NSD',True)],0.25),
 'T3':('T3',[('MAE',False),('CORR',True)],0.10),
 'T4':('T4',[('DSC',True),('NSD',True)],0.25),
 'T5':('T5',[('AUROC',True)],0.10),
 'T6':('T67',[('T6_AUROC',True),('T6_F1',True)],0.10),
 'T7':('T67',[('T7_AUROC',True),('T7_F1',True)],0.10),
}
def scored(tbl):
    return [r for r in D[tbl]['rows'] if r['status']=='SCORED']
def per_team(tbl,mets,basis):
    """basis: 'best' -> pick the row maximising mean normalised rank isn't well defined; use per-metric best.
       'latest' -> the chronologically last SCORED row."""
    out={}
    rows=scored(tbl)
    for sub in {r['submitterid'] for r in rows}:
        rs=sorted([r for r in rows if r['submitterid']==sub],key=lambda x:int(x['createdOn']))
        if basis=='latest':
            r=rs[-1]; out[sub]={m:(float(r[m]) if r.get(m) not in (None,'') else None) for m,_ in mets}
        else:  # per-metric best across that team's rows
            d={}
            for m,hi in mets:
                vals=[float(r[m]) for r in rs if r.get(m) not in (None,'')]
                d[m]=(max(vals) if hi else min(vals)) if vals else None
            out[sub]=d
    return out
def comp_rank(vals,hi):
    """competition ranking: ties share the better (lower) rank. vals: {team: v}"""
    xs=sorted(vals.items(),key=lambda kv: -kv[1] if hi else kv[1])
    ranks={};i=0
    while i<len(xs):
        j=i
        while j+1<len(xs) and xs[j+1][1]==xs[i][1]: j+=1
        for k in range(i,j+1): ranks[xs[k][0]]=i+1
        i=j+1
    return ranks
def task_ranks(task,basis,override=None):
    tbl,mets,_=TASKS[task]
    pt=per_team(tbl,mets,basis)
    if override:
        pt=dict(pt); pt[US]=override
    per_metric={}
    for m,hi in mets:
        vals={s:d[m] for s,d in pt.items() if d.get(m) is not None}
        per_metric[m]=(comp_rank(vals,hi),len(vals))
    teams=set().union(*[set(r.keys()) for r,_ in per_metric.values()]) if per_metric else set()
    mean={}
    for s in teams:
        rs=[r[s] for r,_ in per_metric.values() if s in r]
        if rs: mean[s]=sum(rs)/len(rs)
    return mean,per_metric,pt
def unified(basis,overrides=None,worst_fill=True):
    overrides=overrides or {}
    allteams=set()
    tr={}
    for t in TASKS:
        mean,pm,pt=task_ranks(t,basis,overrides.get(t))
        tr[t]=(mean,max([n for _,n in pm.values()]+[0]))
        allteams|=set(mean.keys())
    rows=[]
    for s in allteams:
        num=den=0.0; cov=0; detail={}
        for t,(w) in [(t,TASKS[t][2]) for t in TASKS]:
            mean,n=tr[t]
            if s in mean: r=mean[s]; cov+=1
            elif worst_fill: r=n+1
            else: continue
            detail[t]=round(r,2); num+=w*r; den+=w
        rows.append((num/den if den else 99,s,cov,detail))
    rows.sort()
    return rows,tr
if __name__=='__main__':
    for basis in ('best','latest'):
        print(f"\n################ BASIS = {basis.upper()} ################")
        for t in TASKS:
            mean,pm,pt=task_ranks(t,basis)
            tbl,mets,w=TASKS[t]
            print(f"\n-- {t} (weight {w:.0%}) : {len(mean)} teams scored")
            for m,hi in mets:
                r,n=pm[m]
                order=sorted([(v[m],s) for s,v in pt.items() if v.get(m) is not None],key=lambda x:-x[0] if hi else x[0])
                line=' | '.join(f"{team(s)[:14]} {v:.3f}{'*' if s==US else ''}" for v,s in order)
                print(f"   {m} ({'hi' if hi else 'lo'}) n={n}: {line}")
            ours=mean.get(US)
            print(f"   MEAN-OF-METRIC-RANKS: ours={ours}  " + ' '.join(f"{team(s)[:12]}={v:g}" for s,v in sorted(mean.items(),key=lambda kv:kv[1])))
        rows,tr=unified(basis)
        print(f"\n== UNIFIED ({basis}, worst-fill for missing) ==")
        for i,(sc,s,cov,det) in enumerate(rows,1):
            print(f"  {i:>2}. {team(s)[:16]:<16} wAvg={sc:.2f} cov={cov}/7 {det}{'   <<< US' if s==US else ''}")
