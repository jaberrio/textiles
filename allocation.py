"""Align container access times with the AMD device counters. Does not query the server."""
import csv
from datetime import datetime
from audit import ROOT, RUN, audit, insist, memory


def windows(info, partial=False):
    hwfile = RUN / "1-ast20dyl-hw.csv"
    with hwfile.open() as stream:
        hw = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    times = [datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()
             for t in (ROOT/"request-timestamps.txt").read_text().splitlines()]
    insist(times == sorted(times), "Access log order")
    phases = info["phases"]
    insist(184 < len(times) <= 378 and (partial or len(times) == 378), "Request boundaries")
    for k, start, end in [("decode",0,184),("prefill",184,234),("concurrency",234,378)]:
        if k in phases:
            p=phases[k]
            insist(all(p["begin"] <= t <= p["end"] for t in times[start:end]), k + " request range")
    bounds = [("Decode", 0)] + [(f"{depth}K",184+10*i) for i,depth in enumerate([2,8,16,32,64])]
    bounds += [(f"C{c}",234+48*i) for i,c in enumerate([1,2,4])]
    bins = []
    for j,(label,idx) in enumerate(bounds):
        if idx>=len(times):
            break
        start=times[idx]
        # Access logs timestamp response headers, not admission. Stay inside a
        # group, so the next request's prefill does not appear in this window.
        if label == "Decode":
            start=phases["decode"]["begin"]
            end=phases["decode"]["end"]
        elif j+1<len(bounds) and bounds[j+1][1]<=len(times):
            end=times[bounds[j+1][1]-1]
        elif j+1==len(bounds) and "concurrency" in phases:
            end=phases["concurrency"]["end"]
        elif label=="64K" and "prefill" in phases:
            end=phases["prefill"]["end"]
        else:
            break
        if end > hw[-1]["epoch_s"]+0.5:
            break
        samples = [h for h in hw if start<=h["epoch_s"]<end]
        insist(len(samples) > (end-start)*3, label + " telemetry coverage")
        bins.append(dict(window=label, begin=start,end=end,**memory(samples)))
    insist(partial or len(bins)==9, "Incomplete windows")
    return bins, hw


def draw(info, bins, hw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "text.color":"#112940",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#A8BAC6","xtick.color":"#405D70","ytick.color":"#405D70"})
    fig=plt.figure(figsize=(12.2,6.4),facecolor="white")
    fig.text(.065,.925,"When Agnes uses the most GPU memory",fontsize=20,weight="bold")
    fig.text(.065,.876,"ZFlow   /   Dyluhn, seven proposals   /   Four slots   /   Local d6979a0   /   BetterBench",fontsize=11,color="#486175")
    ax=fig.add_axes([.076,.525,.886,.26])
    base=info["phases"]["decode"]["begin"]
    top=max(80,10*(1+int(info["gpu"]["peak_gib"]/10)))
    for k,label,color in (("decode","Decode","#345A9E"),("prefill","Prefill","#007866"),("concurrency","Concurrent requests","#8C4A14")):
        p=info["phases"][k]
        items = [(r["epoch_s"],(r["gtt_bytes"]+r["vram_bytes"])/2**30) for r in hw if p["begin"]<=r["epoch_s"]<=p["end"]]
        xs = [(m-base)/60 for m,_ in items]
        ys = [v for _,v in items]
        ax.axvspan(xs[0],xs[-1],color=color,alpha=.055,linewidth=0)
        ax.plot(xs,ys,color=color,linewidth=1.75)
        ax.text((xs[0]+xs[-1])/2,top+3,label,color=color,weight="bold",fontsize=10,ha="center")
    ax.set_xlim(0,(info["phases"]["concurrency"]["end"]-base)/60)
    ax.set_ylim(0,top)
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E2EAF0",linewidth=.8)
    ax.tick_params(length=0,pad=6)
    ax.set_ylabel("GiB",rotation=0,labelpad=15)
    ax.set_xlabel("Elapsed minutes",labelpad=5)
    bottom=fig.add_axes([.076,.175,.886,.184])
    fig.text(.076,.38,"Median allocation during each workload (GiB)",fontsize=12,weight="bold")
    labels=[r["window"] for r in bins]
    colors=["#345A9E"]+["#007866"]*5+["#8C4A14"]*3
    y=[r["median_gib"] for r in bins]
    bottom.bar(labels,y,width=.70,color=colors)
    for j,m in enumerate(y):
        bottom.text(j,m+2.5,f"{m:.2f}",ha="center",fontsize=10,weight="bold")
    bottom.set_ylim(0,top*1.19)
    bottom.set_xlim(-.6,len(labels)-.4)
    bottom.set_yticks([])
    bottom.tick_params(length=0,pad=6)
    bottom.set_xticks(range(len(labels)), ["Decode"]+[f"Prefill {k}K" for k in (2,8,16,32,64)]+["C1","C2","C4"])
    fig.text(.065,.070,"Device-wide VRAM + GTT sampled about every 250 ms. Allocations can carry over into later phases.",color="#486175")
    fig.text(.065,.038,"Request timestamps approximate group boundaries. C1, C2 and C4 are separate 48-request throughput tests.",color="#486175")
    fig.savefig(ROOT/"gpu-allocation.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    info=audit()
    bins, hw=windows(info)
    with (ROOT/"gpu-windows.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(bins[0]))
        w.writeheader()
        w.writerows(bins)
    draw(info,bins,hw)
    for r in bins:
        print(r["window"],round(r["median_gib"],2),round(r["clock_mean"]))
