"""State: 16 replica locations, builder, seconds, outage mask, 12 reserved resources, just failed mask."""
from common import *

@njit(cache=True)
def initial():
    x=np.zeros(32,np.int32)
    x[:17]=-1
    return x

@njit(cache=True)
def mode(x,i):
    if x[i]<0:return 0
    if x[16]==i:return 1
    return 3 if (x[18]>>(i//2))&1 else 2

@njit(cache=True)
def reserve(x,i,k,sign):
    for r in range(3):
        idx=19+3*k+r
        x[idx]+=sign*D[i%4,r]
        assert 0<=x[idx]<=CAP[k,r]

@njit(cache=True)
def fits(x,i,k):
    for r in range(3):
        if x[19+3*k+r]+D[i%4,r]>CAP[k,r]:return False
    return True

@njit(cache=True)
def start(x,i,k,L):
    assert x[i]<0 and x[16]<0 and fits(x,i,k)
    reserve(x,i,k,1)
    x[i]=k
    x[16]=i
    x[17]=L[i%4,k]

@njit(cache=True)
def release(x,i):
    assert mode(x,i)==2
    reserve(x,i,x[i],-1)
    x[i]=-1

@njit(cache=True)
def eligible(x,a):
    if a==0:return True
    if 1<=a<=64:
        i=(a-1)//4
        return x[16]<0 and x[i]<0 and not (x[18]&(1<<(i//2))) and fits(x,i,(a-1)%4)
    return 65<=a<=80 and mode(x,a-65)==2

@njit(cache=True)
def mask(x):
    m=np.zeros(81,np.bool_)
    m[0]=True
    for a in range(1 if x[16]<0 else 65,81):m[a]=eligible(x,a)
    return m

@njit(cache=True)
def prepare(x,down,stage,g,rates,L):
    if x[16]>=0:
        x[17]-=1
        if not x[17]:x[16]=-1
    x[31]=down&~x[18]
    x[18]=down
    if down==0 or x[16]>=0:return 0,0
    best=0.
    pick=0
    waiting=False
    for i in range(16):
        if x[i]>=0 or not down&(1<<(i//2)):continue
        waiting=True
        for k in range(4):
            v=W[stage,i%4]*rates[stage,i%4]/L[i%4,k]
            if v>best and fits(x,i,k):
                best=v
                pick=1+4*i+k
    evicted=0
    if waiting and not pick:
        # Simulate increasing eviction prefixes, retaining ACTIVE and BUILDING.
        victims=np.full(4,-1,np.int32)
        for k in range(4):
            trial=x.copy()
            removed=0
            while True:
                victim=-1
                low=1e12
                for j in range(16):
                    if trial[j]==k and mode(trial,j)==2:
                        value=g[j%4]-3*PRICE[j%4,k]
                        if value<low:victim,low=j,value
                if victim<0:break
                release(trial,victim)
                removed|=1<<victim
                for i in range(16):
                    if x[i]>=0 or not down&(1<<(i//2)) or not fits(trial,i,k):continue
                    v=W[stage,i%4]*rates[stage,i%4]/L[i%4,k]
                    a=1+4*i+k
                    if v>best or (v==best and a<pick):
                        best,pick,evicted=v,a,removed
        if pick:
            for j in range(16):
                if evicted&(1<<j):release(x,j)
    if pick:start(x,(pick-1)//4,(pick-1)%4,L)
    return pick,evicted

@njit(cache=True)
def apply(x,a,L):
    assert eligible(x,a)
    if 1<=a<=64:start(x,(a-1)//4,(a-1)%4,L)
    elif a>=65:release(x,a-65)

@njit(cache=True)
def cost(x,stage,jobs,early,auto,a):
    occ=0.
    for k in range(4):
        for r in range(3):occ+=x[19+3*k+r]/CAP[k,r]
    lost=0.
    if x[18]:
        for i in range(16):
            bit=1<<(i//2)
            if x[18]&bit:
                if x[i]<0 or x[16]==i:m=jobs[i]
                elif x[31]&bit:m=early[i]
                else:continue
                lost+=m*W[stage,i%4]
    return lost,1.5*occ,2.*(int(auto>0)+int(1<=a<=64))

@njit(cache=True)
def observe(x,stage,b,q,g,rates,L,t):
    # Public features: phase, belief, time, impact, risk, location, mode, capacity and times.
    o=np.zeros(4+3+3+16*13+12+16,np.float32)
    o[stage]=1.
    o[4:7]=b
    o[7]=(300-t)/300
    o[8]=x[17]/8
    o[9]=x[16]<0
    for i in range(16):
        j=10+13*i
        r=i%4
        o[j+mode(x,i)]=1
        if x[i]>=0:o[j+4+x[i]]=1
        o[j+8]=(x[18]>>(i//2))&1
        o[j+9]=q[(i//2)%2]/.25
        o[j+10]=W[stage,r]/4
        o[j+11]=rates[stage,r]/12
        o[j+12]=(g[r]-3*(PRICE[r,x[i]] if x[i]>=0 else MINPRICE[r]))/32
    for k in range(4):
        for r in range(3):o[218+3*k+r]=x[19+3*k+r]/CAP[k,r]
        for j in range(4):o[230+4*j+k]=L[j,k]/8
    return o
