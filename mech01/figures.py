"""Generate SVG figures and first-divergence diagnostics directly from the registered results."""
import csv
import numpy as np
from .stats import OUT,table
from .run import read,registration,PA

def evidence():
    rows=[]
    for seed in registration()["seeds"]:
        scenes=read("replay",seed)["conditions"]
        y=[[r["output"][-1] for r in s["reference"]] for s in scenes.values()]
        tr=[scenes["full"]["results"][k]["trace"] for k in (PA,"GRAR")]
        row=dict(seed=seed,reference_outputs_equal=int(y[0]==y[1]==y[2]))
        for key in ("k","output","generated"):
            row["first_"+key]=next((t for t,(a,b) in enumerate(zip(*tr))
                if np.max(abs(np.subtract(a[key],b[key])))>1e-10),-1)
        rows.append(row)
    table("source_actions.csv",rows)
    print("Common reference outputs",sum(r["reference_outputs_equal"] for r in rows),
          "different actions before different output",sum(0<=r["first_k"]<r["first_output"] for r in rows),
          "first output coincides with first generated difference",
          sum(0<=r["first_output"]==r["first_generated"] for r in rows))

def draw(filename,title,subtitle,rows,limits,ticks):
    x0,x1=288,766
    def x(v):
        return x0+(x1-x0)*(v-limits[0])/(limits[1]-limits[0])
    bottom=123+len(rows)*50
    height=bottom+62
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}">',
         '<rect width="100%" height="100%" fill="#fafbf9"/>',
         '<g font-family="Segoe UI,Arial,sans-serif" fill="#17334a">']
    def text(a,b,value,size=16,weight=400,anchor="start"):
        svg.append(f'<text x="{a}" y="{b}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')
    def line(a,b,c,d,color,width):
        svg.append(f'<path d="M{a},{b} L{c},{d}" stroke="{color}" stroke-width="{width}"/>')
    text(28,41,title,26,650)
    text(28,72,subtitle,16)
    text(805,107,"Mean    [95% interval]",15,600)
    for i,label in enumerate(rows):
        y=148+i*50
        if i%2==0:
            svg.append(f'<rect x="17" y="{y-23}" width="1066" height="46" fill="#eef3f3"/>')
    for t in ticks:
        line(x(t),119,x(t),bottom,"#71889a" if t==0 else "#d6dfe1",1.7 if t==0 else 1)
        text(x(t),bottom+26,t,15,400,"middle")
    for i,(label,d,color) in enumerate(rows):
        y=148+i*50
        avg,lo,hi=[float(d[k]) for k in ("mean","lo","hi")]
        assert limits[0]<=lo<=avg<=hi<=limits[1]
        text(28,y+6,label,16,600)
        line(x(lo),y,x(hi),y,color,3)
        for v in (lo,hi):
            line(x(v),y-6,x(v),y+6,color,2)
        svg.append(f'<circle cx="{x(avg)}" cy="{y}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>')
        text(805,y+6,f"{avg:.3f}   [{lo:.3f}, {hi:.3f}]",16)
    svg.append("</g></svg>")
    (OUT/(filename+".svg")).write_text("\n".join(svg),encoding="utf8")

def figures():
    with (OUT/"summary.csv").open() as f:
        stats={(r["group"],r["series"]):r for r in csv.DictReader(f)}
    with (OUT/"contrasts.csv").open() as f:
        effects={r["contrast"]:r for r in csv.DictReader(f)}
    teal,blue,orange="#007969","#365e99","#b45322"
    draw("interaction","Does feedback increase the PA advantage?",
         "Comparator minus PA in CFL percentage points. Interaction = full minus off. Positive values favor PA.",
         [(m+"  /  "+label,effects[key+m],color) for m in ("GRAR","MAPPO") for label,key,color in
          [("full feedback","adv_full_",teal),("feedback off","adv_off_",blue),("interaction","interaction_",orange)]],
         (-3,8.5),[-2,0,2,4,6,8])
    draw("fixed","Fixed actions isolate the feedback effect",
         "Mean CFL (%) across 100 paired scenarios. Each source supplies one fixed sequence per scenario.",
         [(n+"  /  g = "+v,stats["replay",k+"_"+n],color) for n,color in [(PA,teal),("GRAR",blue)]
          for k,v in [("full","1"),("half","0.5"),("off","0")]],(0,7.5),list(range(8)))
    draw("switches","Risk features and logit guidance",
         "Full feedback only. Mean CFL (%) with scenario bootstrap intervals. Lower values indicate less loss.",
         [(n,stats["policy","full_"+k],color) for n,k,color in [
          ("Both off","MAPPO",blue),("Risk input only","Input-only",blue),
          ("Guidance only","Guide-only",teal),("Both on",PA,teal)]],(0,13),list(range(0,13,2)))

if __name__=="__main__":
    evidence()
    figures()
