import numpy as np
def index(g):
    # Mean radiation during predicted daylight; proxy, not a true clear-sky index.
    return g.sum(axis=1)/np.maximum((g>0).sum(axis=1),1)

def transitions(obs,nwp,k=3):
    cut=np.quantile(index(obs),np.arange(1,k)/k)
    bins=np.quantile(index(nwp),np.arange(1,k)/k)
    s=np.searchsorted(cut,index(obs))
    f=np.searchsorted(bins,index(nwp))
    def freq(i,j,n):
        a=np.ones((n,k))
        np.add.at(a,(i,j),1)
        return a/a.sum(axis=1,keepdims=True)
    return cut,bins,freq(s[:-1],s[1:],k),freq(s,f,k),freq(k*s[:-2]+s[1:-1],s[2:],k*k)

def gate(model,history,forecast):
    cut,bins,P,E,Q=model
    prev=np.searchsorted(cut,index(history))
    new=np.searchsorted(bins,index(forecast))
    i=prev[1:]
    def update(prior):
        post=prior*E[:,new].T
        return post/post.sum(axis=1,keepdims=True)
    posterior=update(P[i])
    return 1-posterior[np.arange(len(i)),i],posterior,update(Q[len(P)*prev[:-1]+i]),i
