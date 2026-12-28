"""Render signed paired differences and the prespecified stage diagnostic."""
from .core import OUT,csvrows,verify
def figures():
    verify()
    rows=csvrows(OUT/"paired.csv")
    phases=csvrows(OUT/"phase_summary.csv")
    green,amber,ink="#007569","#b34f22","#162f47"
    svg=[]
    def text(x,y,s,size=16,weight=400,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,a,b,color="#d6e0e5",w=1):
        svg.append(f'<path d="M{x},{y} L{a},{b}" stroke="{color}" stroke-width="{w}"/>')
    def dot(x,y,c):
        svg.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{c}" stroke="#fff" stroke-width="1"/>')
    def start(title,subtitle):
        svg[:]=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="490" viewBox="0 0 1080 490">',
                '<rect width="1080" height="490" fill="#fbfcfa"/><g font-family="Segoe UI,Arial,sans-serif" fill="#162f47">']
        text(30,44,title,27,650)
        text(30,75,subtitle)
    def save(name):
        text(30,468,"WIN40   /   40 outcome-selected scenarios   /   diagnostics at observed states only",15)
        (OUT/name).write_text("\n".join(svg+["</g></svg>"]),encoding="utf8")
    start("Which changes reduce the action-selection gap?",
          "Mean reduction in CFL percentage points and 95% paired intervals. Positive values favor the change.")
    data={(r["baseline"],r["alternative"]):r for r in rows
          if (r["label"],r["phase"],r["subset"])==("closed","all","all")}
    contrasts=[("Mixed risk, 3 to 8 steps","mix3","mix8"),("Mixed risk, 3 to 16 steps","mix3","mix16"),
        ("Shortfall only, 8 steps","mix8","gap8"),("Reselect, mixed risk at 8","mix8","pa_mix8"),
        ("Reselect, shortfall at 8","gap8","pa_gap8"),("Actor alone vs full","full","actor"),
        ("Risk alone vs full","full","risk"),("Reselect at 8 vs full","full","pa_mix8")]
    x=lambda v:570+800*v
    for n in (-.3,-.2,-.1,0,.1,.2):
        line(x(n),98,x(n),410,ink if n==0 else "#d6e0e5",1.4 if not n else 1)
        text(x(n),432,f"{n:g}",15,400,"middle")
    for i,(label,a,b) in enumerate(contrasts):
        r=data[a,b]
        mean,lo,hi=[float(r[k]) for k in ("reduction","lo","hi")]
        y=120+38*i
        color=green if lo>0 else amber if hi<0 else ink
        text(30,y+5,label,16,550)
        line(x(lo),y,x(hi),y,color,3)
        for z in (lo,hi):
            line(x(z),y-5,x(z),y+5,color,2)
        dot(x(mean),y,color)
        text(815,y+5,f"{mean:+.4f}  [{lo:.4f}, {hi:.4f}]",15)
    save("paired.svg")
    start("Where can a single action change improve CFL?",
          "Counts under adaptive continuation. A state may improve in several groups. No counts are added across groups.")
    data=[r for r in phases if r["label"]=="closed" and r["phase"]!="all"]
    for j,k in enumerate(["phase","improvable","mapping_positive","release_positive","both_positive"]):
        x=[40,165,405,630,845][j]
        text(x,127,["Steps","Any improvement","Mapping only","Release only","Both"][j],16,650)
        for i,row in enumerate(data):
            y=174+i*70
            if j==0:
                text(x,y+6,row[k],18,600)
            else:
                n=int(row[k])
                line(x,y,x+135,y,"#e4ebeb",17)
                line(x,y,x+n/160*135,y,[ink,ink,green,amber,"#6172a1"][j],17)
                text(x+146,y+5,str(n)+("/"+row["n"] if j==1 else ""),15)
    save("phases.svg")
if __name__=="__main__":
    figures()
