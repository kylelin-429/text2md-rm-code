import collections
import numpy as np
from scipy.stats import spearmanr


def metrics(rows):
    if not rows:return {}
    y=np.array([r['score'] for r in rows]); p=np.array([r['prediction'] for r in rows]); e=p-y
    out={'n':len(rows),'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e**2).mean())),
         'bias':float(e.mean()),'within_5':float((np.abs(e)<=5).mean()),'within_10':float((np.abs(e)<=10).mean()),
         'rounded_exact':float((np.rint(p)==y).mean()),
         'pearson':float(np.corrcoef(y,p)[0,1]) if np.ptp(y)>0 and np.ptp(p)>0 else 0.,
         'spearman':float(spearmanr(y,p).statistic) if np.ptp(y)>0 and np.ptp(p)>0 else 0.}
    def huber(error):
        error=np.asarray(error);a=np.abs(error)
        return np.where(a<=5,.5*error**2,5*(a-2.5))
    out['huber_absolute']=float(huber(e).mean())
    groups=collections.defaultdict(list)
    for r in rows:groups[r['group_key']].append(r)
    wins=[]; gaps=[]; macros=[]; top=[]; ties=0;group_losses=[]
    for group in groups.values():
        a=np.array([r['score'] for r in group]); b=np.array([r['prediction'] for r in group]); local=[];errors=[]
        for i in range(len(group)):
            for j in range(i):
                if group[i]['md_key']==group[j]['md_key']:continue
                d=a[i]-a[j]
                errors.append((b[i]-b[j])-d)
                if d==0:ties+=1;continue
                hit=float((b[i]-b[j])*d>0) if b[i]!=b[j] else .5
                wins.append(hit);gaps.append(abs(d));local.append(hit)
        if local:
            macros.append(np.mean(local));top.append(float(a[np.argmax(b)]==a.max()))
        if errors:group_losses.append(float(huber(errors).mean()))
    wins=np.array(wins);gaps=np.array(gaps)
    out.update(pair_count=len(wins),true_tie_pairs=ties,group_count=len(macros),
               pair_accuracy=float(wins.mean()) if len(wins) else 0.,
               pair_accuracy_macro=float(np.mean(macros)) if macros else 0.,
               top1_accuracy=float(np.mean(top)) if top else 0.)
    out['huber_difference']=float(np.mean(group_losses)) if group_losses else 0.
    out['huber_total']=out['huber_absolute']+out['huber_difference']
    for threshold in [2,5,10,20]:
        selected=wins[gaps>=threshold]
        out[f'pair_accuracy_gap{threshold}']=float(selected.mean()) if len(selected) else 0.
        out[f'pair_count_gap{threshold}']=len(selected)
    return out
