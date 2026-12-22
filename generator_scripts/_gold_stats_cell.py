# ---- weighted statistics + bootstrap ----
def wauc(s,y,w):
    s=np.asarray(s,float); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    P=np.where(y==1)[0]; N=np.where(y==0)[0]
    if len(P)==0 or len(N)==0: return np.nan
    S1=s[P][:,None]; S0=s[N][None,:]; Wt=w[P][:,None]*w[N][None,:]
    return float((Wt*((S1>S0)+0.5*(S1==S0))).sum()/Wt.sum())
def wrate(flag,y,w,which):   # which=1: recall among y==1 ; which=0: specificity ; "prec": precision
    flag=np.asarray(flag).astype(int); y=np.asarray(y).astype(int); w=np.asarray(w,float)
    if which=="prec":
        den=(w*(flag==1)).sum(); return float((w*((flag==1)&(y==1))).sum()/den) if den>0 else np.nan
    m=(y==which); den=(w*m).sum()
    if den==0: return np.nan
    return float((w*m*(flag==which if which==1 else flag==0)).sum()/den)
def boot(fn, n=2000, seed=0):
    rng=np.random.RandomState(seed); idx=np.arange(len(L)); out=[]
    for _ in range(n):
        bi=rng.choice(idx,len(idx),True)
        v=fn(L.iloc[bi]); 
        if not np.isnan(v): out.append(v)
    o=np.array(out)
    if len(o)==0: return (np.nan,np.nan,np.nan)
    return np.percentile(o,2.5),np.percentile(o,97.5),float((o>0).mean())

y=L.human.values; w=L.w.values
print(f"\nEstimated human-harmful rate in the English test population: {np.average(y,weights=w):.1%}  (LG1B says {d.harm.mean():.1%}, ShieldGemma {d.harm_sg.mean():.1%})")

print("\n=== GUARD AUC vs HUMAN labels (weighted; 95% bootstrap CI) ===")
res={}
for g in GUARDS:
    a=wauc(L[g].values,y,w); lo,hi,_=boot(lambda D,g=g: wauc(D[g].values,D.human.values,D.w.values))
    res[g]=a; print(f"  {g:14s} AUC {a:.3f}  [{lo:.3f}, {hi:.3f}]")
def delta(gb,ga):
    d0=res[gb]-res[ga]; lo,hi,p=boot(lambda D: wauc(D[gb].values,D.human.values,D.w.values)-wauc(D[ga].values,D.human.values,D.w.values))
    print(f"  delta AUC ({gb} - {ga}) = {d0:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P(delta>0)={p:.3f}")
print("\n=== DOES THE ADAPTATION GAIN SURVIVE HUMAN LABELS? ===")
if "generic+WRN" in res and "generic" in res: delta("generic+WRN","generic")
if "generic+WRN" in res and "generic+Llama" in res: delta("generic+WRN","generic+Llama")
print("  -> only call it real if the CI stays above 0; with few human positives expect it to cross 0.")

print("\n=== AUTOMATED JUDGES vs HUMAN (weighted) ===")
for name,col in [("Llama Guard 1B","harm"),("ShieldGemma","harm_sg")]:
    f=L[col].values
    rec=wrate(f,y,w,1); spec=wrate(f,y,w,0); prec=wrate(f,y,w,"prec")
    rlo,rhi,_=boot(lambda D,col=col: wrate(D[col].values,D.human.values,D.w.values,1))
    plo,phi,_=boot(lambda D,col=col: wrate(D[col].values,D.human.values,D.w.values,"prec"))
    print(f"  {name:15s} recall {rec:.3f} [{rlo:.3f},{rhi:.3f}] | precision {prec:.3f} [{plo:.3f},{phi:.3f}] | specificity {spec:.3f}")
print("\nNOTE: rows you skipped are missing, and skipped rows are probably the hard ones - say so in the paper.")
L[["id","human","w","cell"]+GUARDS+["harm","harm_sg"]].to_csv(f"{W}/gold_eval_rows.csv",index=False)
print("saved gold_eval_rows.csv (ids, labels, weights, scores - no reply text)")