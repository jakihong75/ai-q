import numpy as np, json, itertools, math
rng_global=np.random.default_rng(20261219)
X=np.linspace(0,1,401); dx=X[1]-X[0]
# contexts: list of (eat_payoff array, skip_payoff)
def mono(thresholds): return [(X.copy(), t) for t in thresholds]
def nonmono(optima, width=0.45):
    return [(np.maximum(0,1-((X-o)/width)**2), 0.35) for o in optima]
CONDS={
 'single_mono': mono([0.5]),
 'single_nonmono': nonmono([0.5]),
 'multi_mono': mono([0.2,0.5,0.8]),
 'multi_nonmono': nonmono([0.25,0.5,0.75]),
}
TRANSFER=mono([0.35,0.65])+nonmono([0.35,0.65])+[(X**2,0.4),(np.sqrt(X),0.7)]
def bins_of(edges):
    return np.searchsorted(edges,X,side='right')  # 0..k-1 where k=len+1
def perf(edges, contexts):
    b=bins_of(edges); k=len(edges)+1; total=0.0
    for eat,skip in contexts:
        # per bin mean eat
        s=np.bincount(b,weights=eat,minlength=k); n=np.bincount(b,minlength=k)
        mean=np.divide(s,n,out=np.zeros(k),where=n>0)
        chosen=np.maximum(mean,skip)
        total+=np.sum(chosen[b])/len(X)
    return total/len(contexts)
def oracle(contexts):
    return np.mean([np.mean(np.maximum(eat,skip)) for eat,skip in contexts])
def r2(edges):
    b=bins_of(edges); k=len(edges)+1
    s=np.bincount(b,weights=X,minlength=k); n=np.bincount(b,minlength=k)
    mean=np.divide(s,n,out=np.zeros(k),where=n>0)
    resid=np.mean((X-mean[b])**2); return 1-resid/np.var(X)
def fitness(edges, contexts, cost):
    return perf(edges,contexts)-cost*(len(edges)+1)
def mutate(edges,rng):
    e=list(edges); r=rng.random()
    if r<0.55 and e:
        i=rng.integers(len(e)); e[i]=np.clip(e[i]+rng.normal(0,0.05),0.01,0.99)
    elif r<0.8:
        e.append(rng.uniform(0.01,0.99))
    elif e:
        e.pop(rng.integers(len(e)))
    e=sorted(set(np.round(e,4)))
    # drop too-close edges
    out=[]
    for v in e:
        if not out or v-out[-1]>0.01: out.append(float(v))
    return np.array(out)
def evolve(contexts,cost,seed,pop_n=100,gens=120):
    rng=np.random.default_rng(seed)
    pop=[]
    for _ in range(pop_n):
        k=rng.integers(0,8); pop.append(np.sort(rng.uniform(0.02,0.98,k)) if k else np.array([]))
    for g in range(gens):
        fits=np.array([fitness(e,contexts,cost) for e in pop])
        order=np.argsort(-fits); pop=[pop[i] for i in order]; fits=fits[order]
        new=pop[:5]
        while len(new)<pop_n:
            cand=rng.integers(0,pop_n,3); parent=pop[cand[np.argmax(fits[cand])]]
            child=mutate(parent,rng)
            if rng.random()<0.3: child=mutate(child,rng)
            new.append(child)
        pop=new
    fits=np.array([fitness(e,contexts,cost) for e in pop])
    return pop[int(np.argmax(fits))], pop, fits

results=[]
for cost in [0.002,0.008]:
  for name,ctx in CONDS.items():
    for seed in range(12):
        best,pop,fits=evolve(ctx,cost,seed*97+hash(name)%1000)
        # sample top distinct-ish population members for H3 correlation
        order=np.argsort(-fits)[:20]
        for i in order[::4]:
            e=pop[i]
            results.append(dict(condition=name,cost=cost,seed=seed,k=int(len(e)+1),
                edges=[round(float(v),3) for v in e],r2=float(r2(e)),
                train_perf=float(perf(e,ctx)),transfer_perf=float(perf(e,TRANSFER)),
                transfer_regret=float(oracle(TRANSFER)-perf(e,TRANSFER))))
    sel=[r for r in results if r['condition']==name and r['cost']==cost]
    # best per seed approx: max train among sampled? just aggregate sampled
    print(cost,name,'k_mean %.2f r2 %.3f train %.3f transfer_regret %.4f'%(
        np.mean([r['k'] for r in sel]),np.mean([r['r2'] for r in sel]),
        np.mean([r['train_perf'] for r in sel]),np.mean([r['transfer_regret'] for r in sel])))
# H3 correlation overall and within-k
r2a=np.array([r['r2'] for r in results]); reg=np.array([r['transfer_regret'] for r in results]); ka=np.array([r['k'] for r in results],float)
print('oracle transfer',oracle(TRANSFER))
print('corr r2 vs regret overall',np.corrcoef(r2a,reg)[0,1],'n',len(results))
# partial corr controlling k (linear residual)
def resid(y,x):
    A=np.vstack([np.ones_like(x),x]).T; coef,*_=np.linalg.lstsq(A,y,rcond=None); return y-A@coef
print('partial corr controlling k',np.corrcoef(resid(r2a,ka),resid(reg,ka))[0,1])
for k in sorted(set(ka.astype(int))):
    m=ka==k
    if m.sum()>=10 and np.std(r2a[m])>1e-6:
        print('k',k,'n',int(m.sum()),'corr',round(float(np.corrcoef(r2a[m],reg[m])[0,1]),3),'r2 range',round(float(r2a[m].min()),3),round(float(r2a[m].max()),3))
json.dump(results,open('/home/hatch/workspace/proactivity/ai-q-pilot/results.json','w'),indent=1)
