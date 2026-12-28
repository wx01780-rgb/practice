"""Dependency-free, vector figures. All data positions are in CFL units."""
import numpy as np

colors=["#59738c","#ad591f","#795bad","#00786b"]
def charts(out,curves,values,deltas,labels):
    def start(title,sub):
        nonlocal svg
        svg=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="490" viewBox="0 0 960 490">',
             '<rect width="960" height="490" fill="#fcfcfa"/>',
             '<g font-family="Segoe UI,Arial,sans-serif" fill="#172e40">']
        text(42,45,title,26,"start",650)
        text(42,75,sub,16,"start")
    def text(x,y,s,size=15,anchor="middle",weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,u,v,color="#d8e1e6",width=1):
        svg.append(f'<path d="M{x},{y} L{u},{v}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y,r,color,opacity=1):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" opacity="{opacity}"/>')
    def save(name):
        (out/(name+".svg")).write_text("\n".join(svg+["</g></svg>"]),encoding="utf8")
    def axes(lo,hi,step):
        def y(v):
            return round(414-300*(v-lo)/(hi-lo),2)
        for v in np.arange(lo,hi+step/2,step):
            line(77,y(v),920,y(v),"#8ca0ad" if v==0 else "#d8e1e6")
            text(62,y(v)+5,f"{v:g}",14,"end")
        return y
    svg=[]
    start("Training CFL by batch","Four sampled episodes per point   /   seed 42   /   lower CFL (%) is better")
    y=axes(0,np.ceil(max(map(max,curves.values()))/5)*5,5)
    x=lambda i:85+825*i/24
    for j,(label,vals) in enumerate(curves.items()):
        c=colors[j+2]
        dot(618+145*j,40,6,c)
        text(631+145*j,45,label,15,"start",600)
        for i,v in enumerate(vals):
            if i:
                line(x(i-1),y(vals[i-1]),x(i),y(v),c,2.5)
            dot(x(i),y(v),3.8,c)
    for i in (0,4,9,14,19,24):
        text(x(i),441,i+1)
    text(495,474,"PPO batch")
    save("training")
    start("CFL across the 100 paired scenarios","Each dot is one scenario (%)   /   box spans Q1 to Q3   /   bar shows median   /   ring shows mean")
    y=axes(0,np.ceil(values.max()/5)*5,5)
    for i,arr in enumerate(values.T):
        x,c=180+210*i,colors[i]
        for j,val in enumerate(arr):
            dot(x-35+((j*47)%97-48)*.95,y(val),3,c,.55)
        q1,mid,q3=np.quantile(arr,[.25,.5,.75])
        svg.append(f'<rect x="{x+23}" y="{y(q3)}" width="44" height="{y(q1)-y(q3)}" stroke="{c}" fill="{c}" fill-opacity=".12"/>')
        line(x+23,y(mid),x+67,y(mid),c,3)
        dot(x+45,y(arr.mean()),6,c)
        dot(x+45,y(arr.mean()),3,"white")
        text(x,453,labels[i],17,"middle",600)
    save("distribution")
    start("Paired CFL differences","PA-MAPPO minus comparator (percentage points)   /   below zero favors PA-MAPPO   /   sorted within each group")
    y=axes(np.floor(min(map(min,deltas.values()))/10)*10,np.ceil(max(map(max,deltas.values()))/10)*10,10)
    for j,(label,d) in enumerate(deltas.items()):
        for i,v in enumerate(sorted(d)):
            x=94+281*j+2.45*i
            line(x,y(0),x,y(v),"#00786b" if v<0 else "#b45a2a",2)
        text(215+281*j,450,label,17,"middle",600)
        text(215+281*j,473,f"Mean {d.mean():+.3f} pp")
    save("differences")
