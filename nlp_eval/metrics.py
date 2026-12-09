"""Pure statistical methods. Confidence refers to correctness of the selected answer."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def arrays(y,c):
    y,c=np.asarray(y,dtype=float),np.asarray(c,dtype=float)
    if y.shape!=c.shape or y.ndim!=1 or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(c).all() or ((c<0)|(c>1)).any():
        raise ValueError('Expected nonempty aligned binary outcomes and probabilities')
    return y,c


def reliability(y,c,bins=10):
    y,c=arrays(y,c)
    idx=np.minimum((c*bins).astype(int),bins-1)
    result=[]
    for i in range(bins):
        mask=idx==i
        if mask.any(): result.append({'bin':i,'lower':i/bins,'upper':(i+1)/bins,'n':int(mask.sum()),'confidence':float(c[mask].mean()),'accuracy':float(y[mask].mean())})
    return result


def metric_summary(y,c,bins=10):
    y,c=arrays(y,c)
    clipped=np.clip(c,1e-6,1-1e-6)
    return {'n':len(y),'accuracy':float(y.mean()),'mean_confidence':float(c.mean()),'ece':sum(b['n']*abs(b['confidence']-b['accuracy']) for b in reliability(y,c,bins))/len(y),'brier':float(np.mean((c-y)**2)),'log_loss':float(-np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))),'auroc':float(roc_auc_score(y,c)) if len(np.unique(y))==2 else None,'confidence_correct':float(c[y==1].mean()) if (y==1).any() else None,'confidence_wrong':float(c[y==0].mean()) if (y==0).any() else None}


def score(y,c,k,kind='asymmetric'):
    y,c=arrays(y,c)
    if k<1: raise ValueError('k must be >=1')
    if kind=='fixed': return y-(k-1)*(1-y)
    if kind=='asymmetric': return y-(k-1)*(1-y)*c
    raise ValueError(kind)


def theoretical_threshold(k,kind):
    if k<1: raise ValueError(k)
    if kind=='fixed': return (k-1)/k
    if kind=='asymmetric': return 0. if k<=2 else (k-2)/(k-1)
    raise ValueError(kind)


def choose_threshold(y,c,k,kind):
    """Exact dev optimization over observed confidence levels + abstain all."""
    y,c=arrays(y,c)
    candidates=np.r_[0.,np.unique(c),np.nextafter(1.,2.)]
    values=score(y,c,k,kind)
    # Tie-break for higher coverage; thresholds are sorted ascending.
    return float(candidates[np.argmax([np.mean(values*(c>=t)) for t in candidates])])


def policy(y,c,k,kind,threshold):
    y,c=arrays(y,c)
    keep=c>=threshold
    return {'threshold':float(threshold),'utility':float(np.mean(score(y,c,k,kind)*keep)),'coverage':float(keep.mean()),'selective_accuracy':float(y[keep].mean()) if keep.any() else None,'selective_risk':float(1-y[keep].mean()) if keep.any() else None}


def fit_calibrator(y,c,kind):
    y,c=arrays(y,c)
    if len(np.unique(y))<2: return None, None
    z=logit(np.clip(c,1e-6,1-1e-6))
    if kind=='platt':
        model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000).fit(z.reshape(-1,1),y)
        a,b=float(model.coef_[0,0]),float(model.intercept_[0])
        return lambda x:expit(a*logit(np.clip(x,1e-6,1-1e-6))+b), {'slope':a,'intercept':b}
    if kind=='temperature':
        def objective(logt):
            v=z/np.exp(logt)
            return np.mean(np.logaddexp(0,v)-y*v)
        t=float(np.exp(minimize_scalar(objective,bounds=(-5,5),method='bounded').x))
        return lambda x:expit(logit(np.clip(x,1e-6,1-1e-6))/t), {'temperature':t}
    raise ValueError(kind)


def paired_ci(a,b,n=5000,seed=42):
    a,b=np.asarray(a),np.asarray(b)
    if a.shape!=b.shape or not len(a) or n<1: raise ValueError('Unaligned bootstrap arrays')
    d=a-b
    rng=np.random.default_rng(seed)
    # Chunked to avoid huge allocations.
    draws=np.concatenate([d[rng.integers(0,len(d),size=(min(256,n-i),len(d)))].mean(axis=1) for i in range(0,n,256)])
    return float(d.mean()),float(np.quantile(draws,.025)),float(np.quantile(draws,.975))
