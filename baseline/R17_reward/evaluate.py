import numpy as np

def evaluate(y,ref,back,refback,stable,over,external=None,pre=None,window=5,scale=2.,eps=1e-8):
 y,ref,back,refback=map(lambda x:np.asarray(x,float),(y,ref,back,refback)); stable=np.asarray(stable,bool);over=np.asarray(over,bool); T=len(y)
 assert T and window>0 and scale>0 and all(len(x)==T for x in (ref,back,refback,stable,over))
 external=np.zeros_like(over) if external is None else np.asarray(external,bool)
 pre=np.zeros(over.shape[1],bool) if pre is None else np.asarray(pre,bool)
 cfl=100*np.maximum(ref-y,0).sum()/ref.sum() if ref.sum()>eps else None
 ok=(y+eps>=.95*ref)&(back<=refback+.05*np.maximum(refback,scale)+eps)&stable&~over.any(axis=1)
 # Require positive reference output somewhere in the confirmation window; idle alone is not evidence.
 rt=next((i+window for i in range(T-window+1) if ok[i:i+window].all() and ref[i:i+window].sum()>eps),None)
 onset=over&~np.vstack([pre,over[:-1]])&~external
 return dict(CFL=cfl,ERT=rt,SDE=int(onset.sum()),censored=rt is None,restricted_time=rt if rt is not None else T)
