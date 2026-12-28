"""Vector charts from paired development data."""
import csv
import numpy as np
from .core import REPORT,ROOT,registered,P,BASE,FB,MAP,SEQ
from .experiment import selection,OLD

def figures():
    registered()
    selected=selection()["selected"]
    def readcsv(name):
        with (REPORT/name).open() as f:
            return list(csv.DictReader(f))
    def save(name):
        (REPORT/name).write_text("\n".join(svg+["</g></svg>"]),encoding="utf8")
    def label(x,y,s,size=16,weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,a,b,c="#d3dfe4",w=1):
        svg.append(f'<path d="M{x},{y} L{a},{b}" stroke="{c}" stroke-width="{w}"/>')
    def dot(x,y,c):
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{c}" stroke="white" stroke-width="1.5"/>')
    def start(title,subtitle):
        svg[:]=['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="480" viewBox="0 0 1040 480">',
                '<rect width="1040" height="480" fill="#fafbf9"/><g font-family="Segoe UI,Arial,sans-serif" fill="#162e47">']
        label(36,45,title,26,650)
        label(36,76,subtitle)
        label(36,457,"WIN40    /    40 outcome-selected scenarios    /    development evidence only",15)
    svg=[]
    teal,orange,blue="#007869","#be5722","#345f95"
    start("Paired advantage of "+selected,"Comparator minus selected PA in CFL percentage points. Positive favors PA. Bars show paired 95% intervals.")
    effects=[r for r in readcsv("paired.csv") if r["group"]=="main" and r["target"]==selected]
    x=lambda v:240+(v+2.5)*45
    for i in range(-2,10,2):
        line(x(i),98,x(i),400,blue if i==0 else "#d3dfe4",1.5 if not i else 1)
        label(x(i),423,i,15,400,"middle")
    for i,row in enumerate(effects):
        y=119+i*37
        avg,lo,hi=[float(row[k]) for k in ("mean","lo","hi")]
        c=teal if lo>0 else orange
        label(36,y+5,row["against"],16,600)
        line(x(lo),y,x(hi),y,c,3)
        for v in (lo,hi):
            line(x(v),y-5,x(v),y+5,c,2)
        dot(x(avg),y,c)
        label(775,y+5,f"{avg:+.3f}   [{lo:.3f}, {hi:.3f}]")
    save("paired.svg")
    start("CFL by training checkpoint","Lower is better. Both MAPPO variants agree at all three checkpoints. Selection uses only the last checkpoint.")
    y=lambda v:390-(v-4)*37
    for j in range(4,12):
        line(85,y(j),735,y(j))
        label(72,y(j)+5,str(j)+"%",14,400,"end")
    for i,j in enumerate(P["steps"]):
        label(95+312*i,419,f"{j:,} steps",15,400,"middle")
    for n,c in [(MAP,blue),(BASE,teal),(FB,orange)]:
        rows=[r for r in readcsv("progress.csv") if r["model"]==n]
        for i,r in enumerate(rows):
            x0,y0=95+312*i,y(float(r["dev_mean"]))
            if i:
                line(x0-312,prev,x0,y0,c,3)
            dot(x0,y0,c)
            prev=y0
        label(746,y0+5,"MAPPO + Seq-MAPPO" if n==MAP else n,16,600)
    save("checkpoints.svg")
    start("Sampled training CFL","Each point is a 10-batch mean (40 episodes). Training uses stochastic actions. Evaluation uses sequential argmax.")
    series={}
    for n in P["models"]:
        with (ROOT/"training"/n/"training.csv").open() as f:
            series[n]=np.array([float(r["CFL"]) for r in csv.DictReader(f)]).reshape(20,10).mean(1)
    top=np.ceil(max(max(v) for v in series.values())/5)*5
    y=lambda v:390-270*v/top
    for v in np.arange(0,top+1,5):
        line(80,y(v),940,y(v))
        label(66,y(v)+4,f"{v:g}%",14,400,"end")
    for i,(n,c) in enumerate(zip(P["models"],(blue,"#925a98",teal,orange))):
        dot(140+220*i,105,c)
        label(151+220*i,110,n)
        for j,v in enumerate(series[n]):
            if j:
                line(80+(j-1)*45,y(series[n][j-1]),80+j*45,y(v),c,2.4)
    for j in (0,4,9,14,19):
        label(80+45*j,416,f"{1600*(j+1):,}",14,400,"middle")
    save("training.svg")
if __name__=="__main__":
    figures()
