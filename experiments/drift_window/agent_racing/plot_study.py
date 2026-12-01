"""Generate the camera/replan and paired racing figure from recorded samples."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE/"results"
BLUE="#14598A"
RUST="#AB5025"
GREY="#567169"
plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],
                     "mathtext.fontset":"stix","font.size":8.5,"axes.titlesize":9,
                     "axes.labelsize":8.2,"legend.fontsize":7.4,"xtick.labelsize":7.7,
                     "ytick.labelsize":7.7,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.linewidth":.65,"pdf.fonttype":42,"ps.fonttype":42,
                     "legend.frameon":False,"lines.linewidth":1.45})


def sensing_and_attack():
    fig, ax=plt.subplots(2,2,figsize=(7.16,3.62))
    fig.subplots_adjust(left=.079,right=.978,bottom=.125,top=.923,wspace=.32,hspace=.88)
    mask, grid, steering, lead=ax.flatten()
    source=DATA/"reveal_early"
    prefix="inner_outside_4651_"
    with np.load(source/(prefix+"full.npz")) as z:
        i=1
        s=np.linspace(30,53,116)
        n=np.linspace(-1,1,21)
        v=z["sensor_visible"][i]
        wet=z["sensor_mean"][i]
        mask.set_facecolor("#e9e9e9")
        m=mask.pcolormesh(s,n,np.ma.masked_where(~v.T,wet.T),cmap="viridis",
                          vmin=.40,vmax=.80,rasterized=False,shading="nearest")
        mask.contour(s,n,z["truth_grid"].T,levels=[.59],colors=["#AD4E25"],linewidths=1.)
        at=np.searchsorted(z["t"],z["sensor_t"][i])
        for key,c,mark in (("q_ego",BLUE,"o"),("q_rival","#9B3B24","^")):
            st,lateral=z[key][at,:2]
            mask.plot(st,lateral,mark,color=c,mec="white",mew=.65,ms=5)
    mask.set(xlim=(33,40.6),ylim=(-.7,.7),xlabel="Track station (m)",ylabel="Offset (m)")
    mask.set_title("(a) Onboard estimate at reveal",loc="left",pad=5)
    bar=fig.colorbar(m,ax=mask,pad=.024,fraction=.047,ticks=[.4,.6,.8])
    bar.ax.set_title(r"$\hat\mu$",fontsize=8,pad=2)
    with (DATA/"attack"/"episodes.csv").open() as f:
        rows=list(csv.DictReader(f))
    matrix=np.array([[sum(r["surface"]==side and int(r["style"])==style and r["arm"]=="full"
                          and r["gate_lead"]=="True" for r in rows)
                      for style in (-1,1)] for side in ("inner","outer")])
    grid.imshow(matrix,cmap="Blues",vmin=0,vmax=8,aspect="auto")
    for (i,j),v in np.ndenumerate(matrix):
        grid.text(j,i,f"{v} / 6",ha="center",va="center",weight="bold",color="white" if v>=5 else "#172A40")
    grid.set_xticks([0,1],["Inside","Outside"])
    grid.set_yticks([0,1],["Inner wet","Outer wet"])
    grid.set_xlabel("Defender preference")
    grid.set_title("(b) Retained passes at the exit gate",loc="left",pad=5)
    for name,label,color,ls in (("full","Forward + contact",BLUE,"-"),("contact","Contact only",RUST,"--")):
        with np.load(source/(prefix+name+".npz")) as z:
            t=z["t"]
            steering.plot(t,z["ego_control"][:,1],color=color,ls=ls)
            ds=z["q_ego"][:,0]-z["q_rival"][:,0]
            lead.plot(t,ds,color=color,ls=ls,label=label)
            lead.plot(t[-1],ds[-1],marker="o" if name=="full" else "s",ms=3.5,color=color)
    for a in (steering,lead):
        a.axvline(.28,color=GREY,ls=":",lw=1.0)
        a.set_xlabel("Time (s)")
    steering.set(xlim=(0,1.),ylim=(-1.2,1.25),ylabel="Steering rate (rad/s)",yticks=[-1,0,1])
    steering.set_title("(c) Matched command history",loc="left",pad=5)
    lead.axhline(.52,color="#888",ls=":",lw=.7)
    lead.set(ylabel=r"Center lead $\Delta s$ (m)",xlim=(-.02,5.22),ylim=(-1.4,1.4))
    lead.set_title("(d) Progress after the observation",loc="left",pad=5)
    lead.legend(loc="upper left",ncol=2,columnspacing=.8,handlelength=1.5,borderpad=.08)
    out=HERE.parents[2]/"paper"/"agent_racing.pdf"
    fig.savefig(out,metadata={"Title":"Drift2Race: observed grip and racing decisions"})
    plt.close(fig)


def defense_and_recovery():
    fig, (slip, lead, recovery)=plt.subplots(1,3,figsize=(7.16,2.03))
    fig.subplots_adjust(left=.070,right=.984,top=.855,bottom=.33,wspace=.37)
    match=DATA/"defense_v2_closing"/"defense_closing_58_122_cutback_full.npz"
    with np.load(match) as z:
        t=z["t"]
        alongside=(z["full_clearance"]<=0)&(z["rival_clearance"]<=0)
        slip.fill_between(t,-20.,20.,where=alongside,color="#E2E8EA",step="mid")
        beta=np.rad2deg(z["ego"][:,5])
        slip.plot(t,beta,color=BLUE)
        measured=(abs(beta)>=8)&(abs(z["ego"][:,4])>=.45)&(z["rear"]>=.82)
        slip.plot(t,np.where(measured,beta,np.nan),color=RUST,lw=2.9)
    slip.set_title("(a) Faster closing challenger",loc="left",pad=5)
    slip.set(xlabel="Time (s)",ylabel=r"Leader $\beta$ (deg)")
    for arm,label,style,color in (("full","Full agent","-",BLUE),("grip","Grip cap","--",RUST)):
        with np.load(DATA/"defense_v2_replicate"/("defense_rep_outside_5067_"+arm+".npz")) as z:
            gap=z["q_ego"][:,0]-z["q_rival"][:,0]
            lead.plot(z["t"],gap,style,color=color,label=label)
    lead.axhline(0,lw=.5,color=GREY,ls=":")
    lead.set(xlabel="Time (s)",ylabel=r"Lead $\Delta s$ (m)")
    lead.set_title("(b) Same-start defense",loc="left",pad=5)
    lead.legend(loc="upper left",handlelength=1.4,borderpad=.06)
    for arm,label,style,color in (("feedback","Racing feedback","-",BLUE),
                                  ("immediate_grip","Grip after impulse","--",RUST),
                                  ("open","Open-loop inputs",":",GREY)):
        tag="attack_v2_inner_outside_4229_full_recovery_01_"+arm
        with np.load(DATA/"recovery_race"/(tag+".npz")) as z:
            m=json.loads((DATA/"recovery_race"/(tag+".json")).read_text())
            elapsed=z["t"]-m["intervention"]["tick"]*.01
            active=elapsed>=-1e-8
            b=np.rad2deg(z["ego"][:,5])
            recovery.plot(elapsed[active],b[active],style,color=color,label=label)
            recovery.plot(elapsed[-1],b[-1],"x" if m["status"]!="gate" else "o",color=color,ms=3.4)
    recovery.set(xlabel="Time after impulse (s)",ylabel=r"Ego $\beta$ (deg)")
    recovery.set_title("(c) Recovery during a race",loc="left",pad=5)
    handles,labels=recovery.get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower center",bbox_to_anchor=(.71,.005),columnspacing=.9)
    out=HERE.parents[2]/"paper"/"agent_defense_recovery.pdf"
    fig.savefig(out,metadata={"Title":"Defending and recovering with Drift2Race"})
    plt.close(fig)


if __name__=="__main__":
    sensing_and_attack()
    defense_and_recovery()
