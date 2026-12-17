"""Render the seed-42 ranking and catalog chart used in the PDF."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

def main():
    data=json.loads((Path(__file__).parent/"results/quick_42.json").read_text(encoding="utf-8"))
    ranks={x["model"]:x["NDCG@10"] for x in data["metrics"]}
    ranks["Popularity"]=data["study"]["popularity"]["NDCG@10"]
    names=sorted(ranks,key=ranks.get)
    totals=[data["study"]["by_model"][m]["distinct_books"] for m in names]
    fig,axs=plt.subplots(1,2,figsize=(9.8,4.25),sharey=True)
    fig.subplots_adjust(left=.193,right=.98,top=.86,bottom=.12,wspace=.14)
    for j,(ax,values,label,xmax) in enumerate(zip(axs,([ranks[m] for m in names],totals),
            ["NDCG@10","Số đầu sách khác nhau"],[.123,1510])):
        bars=ax.barh(names,values,height=.61,color=["#087267" if m in ("WeightedHybrid","StackingHybrid")
            else "#ad581c" if m=="Popularity" else "#466683" for m in names])
        ax.set_xlim(0,xmax)
        ax.set_title(label,loc="left",weight="bold",fontsize=12,color="#143049",pad=9)
        ax.tick_params(axis="both",length=0,labelsize=9.2,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e6eaee")
        ax.spines[:].set_visible(False)
        if j==0:
            ax.set_xticks([0,.025,.05,.075,.10])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:.3f}".replace(".",",")))
        else:
            ax.set_xticks([0,300,600,900,1200])
        ax.bar_label(bars,labels=[str(n) if j else f"{n:.4f}".replace(".",",") for n in values],
                     padding=4,fontsize=9.1,color="#18324c")
    fig.savefig("quick_rank.pdf",bbox_inches="tight")
if __name__=="__main__":
    main()
