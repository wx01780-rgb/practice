"""Integer seconds with one failed substep for a warm handover.
s[:8] modes, s[8:16] build countdown, s[16:20] outage age (-1 up),
s[20:28] warm residence. Common kernel for environment and both planners.
"""
import numpy as np
from numba import njit
NONE,BUILDING,WARM,SWITCHING,ACTIVE=range(5)

@njit(cache=True)
def initial():
    s=np.zeros(28,np.int32)
    s[16:20]=-1
    return s

@njit(cache=True)
def prepare(s,down):
    prior=s[16:20].copy()
    for j in range(4):s[16+j]=prior[j]+1 if down[j] else -1
    free=4
    busy=False
    cold=-1
    evict=-1
    for i in range(8):
        j=i//2
        if s[i]==3:s[i]=4
        if s[i]==2:s[20+i]+=1
        if s[i]==1:
            s[8+i]-=1
            if not s[8+i]:
                s[i]=4 if prior[j]>=0 else 2
                s[20+i]=0
            else:busy=True
        if not down[j] and s[i]>=3:s[i]=0
        if down[j] and s[i]==2:s[i]=3
        if s[i]!=2:s[20+i]=0
        if s[i]:free-=1
        if s[i]==2 and (evict<0 or i%2>evict%2):evict=i
        if down[j] and not s[i]:
            if cold<0 or i%2<cold%2 or (i%2==cold%2 and s[16+j]>s[16+cold//2]):cold=i
    if busy or cold<0 or (free==0 and evict<0):return -1,-1
    if not free:
        s[evict]=0
        s[20+evict]=0
    else:evict=-1
    s[cold]=1
    s[8+cold]=4
    return cold,evict

@njit(cache=True)
def legal(s):
    a=np.zeros(17,np.bool_)
    a[0]=True
    n=0
    for i in range(8):
        if s[i]:n+=1
        if s[i]==2:a[9+i]=True
    if n<4 and not s[8:16].max():
        for i in range(8):
            if s[i]==0 and s[16+i//2]>=0:return a
        for i in range(8):a[i+1]=s[i]==0
    return a

@njit(cache=True)
def apply(s,a,auto):
    if 1<=a<=8:
        s[a-1]=1
        s[7+a]=4
    if a>=9:
        s[a-9]=0
        s[11+a]=0
    occ=0
    failure=0
    for i in range(8):
        if s[i]:occ+=1
        if s[16+i//2]>=0 and s[i]!=4:
            failure+=(3-2*(i%2))*(1 if s[i]==3 else 5)
    return failure,2*occ,int(auto>=0)+int(1<=a<=8)

@njit(cache=True)
def observe(s,z,t):
    v=np.zeros(116,np.float32)
    for j in range(4):
        a=6*j
        v[a:a+4]=z[j]
        v[a+4]=s[16+j]<0
        v[a+5]=max(0,min(30,s[16+j]))/30
    free=4
    for i in range(8):
        a=24+9*i
        v[a]=(3-2*(i%2))/3
        v[a+1]=s[16+i//2]<0
        v[a+2+s[i]]=1
        v[a+7]=s[i+8]/4
        if s[i]==0:v[a+8]=v[6*(i//2)+5]
        else:free-=1
    v[96]=free/4
    v[97]=s[8:16].max()/4
    v[98]=(300-t)/300
    v[99:]=legal(s)
    return v
