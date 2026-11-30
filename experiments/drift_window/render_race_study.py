"""Render one Chinese-annotated video from the recorded race study episodes."""

import argparse
import bisect
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from model import Bend
from race_rollout import WIDTH, car_corners

W, H, FPS = 1600, 900, 24
BG = "#f3f5f7"
PLAIN = "#ffffff"
INK = "#142634"
MUTED = "#506373"
LINE = "#d9e2e8"
BLUE = "#255a9b"
RED = "#ba4c32"
GREEN = "#197257"
TEAL = "#217c8b"
GRAY = "#697988"
FAIL = "#a13e38"
FONT_DIR = Path("/usr/share/fonts/opentype/noto")
TRACKS = [(55, 154, 783, 637), (817, 154, 1545, 637)]

METHOD_NAMES = {
    "drift_race":"Drift+Race", "open_nlp":"开放侧偏 NLP", "grip_nlp":"纯抓地 NLP",
    "mppi_warm":"MPPI（热启动）", "sgtp_core_warm":"SGTP 核心（热启动）",
    "raceline_feedback":"赛车线跟踪",
}


@lru_cache(maxsize=64)
def font(size, bold=False):
    path = FONT_DIR / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")
    return ImageFont.truetype(str(path),size,index=2)


def text(draw, at, caption, size=24, color=INK, bold=False, anchor="lt"):
    draw.text(at,caption,font=font(size,bold),fill=color,anchor=anchor)


def label(draw, center, caption, color, fill, size=20, fixed=None):
    length=draw.textlength(caption,font=font(size,True))
    width=max(length+24,fixed or 0)
    x,y=center
    draw.rounded_rectangle((x-width/2,y-20,x+width/2,y+20),radius=12,fill=fill)
    text(draw,(x,y),caption,size,color,True,"mm")


def header(draw, chapter, title, subtitle):
    text(draw,(56,23),chapter,20,TEAL,True)
    text(draw,(55,53),title,42,INK,True)
    text(draw,(57,109),subtitle,21,MUTED)


def read(path):
    return json.loads(path.read_text())


def dataset(folder, ident, keys):
    with np.load(folder/f"{ident}.npz") as saved:
        return {key:{field:saved[f"{key}_{field}"] for field in (
            "t","ego","rival","stations","controls","body_gap","road_margin","mu",
            "rear_utilization")} for key in keys}


def phase_at(trace,t):
    return min(len(trace["t"])-1,max(0,np.searchsorted(trace["t"],t,side="right")-1))


def pose_at(t,values,query):
    return np.array([np.interp(query,t,column) for column in values.T])


def dashed(draw,points,fill,width=3,period=5):
    for i in range(0,len(points)-1,period*2):
        draw.line(points[i:min(i+period+1,len(points))],fill=fill,width=width,joint="curve")


class CoursePanel:
    def __init__(self,bend,box,which,patch=None,start=31.2,end=49.15):
        self.box=box
        self.start,self.end=start,end
        x0,y0,x1,y1=box
        raw=np.linspace(start,end,550)
        center=bend.center(raw,raw=True).T
        tangent=bend.center(raw,1,raw=True).T
        normal=np.c_[-tangent[:,1],tangent[:,0]]
        normal/=np.linalg.norm(normal,axis=1)[:,None]
        edge=[center+side*normal*(WIDTH/2) for side in (-1,1)]
        points=np.vstack(edge)
        low,high=points.min(axis=0),points.max(axis=0)
        size=high-low
        self.scale=min((x1-x0-65)/size[0],(y1-y0-112)/size[1])
        self.mid=(low+high)/2
        self.origin=np.array([(x0+x1)/2,(y0+y1+51)/2])
        self.center=self.transform(center)
        self.edges=[self.transform(p) for p in edge]
        self.gate=[self.transform(p[np.argmin(abs(raw-which))]) for p in edge]
        self.patch=None
        if patch:
            active=(raw>=patch["start"]) & (raw<=patch["end"])
            self.patch=np.vstack([self.edges[0][active],self.edges[1][active][::-1]])

    def transform(self,points):
        return (np.asarray(points)-self.mid)*[self.scale,-self.scale]+self.origin

    def backdrop(self,draw,caption,color,chip=None):
        draw.rounded_rectangle(self.box,radius=24,fill=PLAIN,outline=LINE,width=2)
        x0,y0,_,_=self.box
        text(draw,(x0+24,y0+22),caption,27,color,True)
        shape=np.vstack([self.edges[0],self.edges[1][::-1]])
        draw.polygon([tuple(p) for p in shape],fill="#e9edf1")
        if self.patch is not None:
            draw.polygon([tuple(p) for p in self.patch],fill="#bee1e6")
        for p in self.edges:
            draw.line([tuple(v) for v in p],fill="#a0afbb",width=2)
        dashed(draw,[tuple(v) for v in self.center],"#bdc8d2",width=2,period=7)
        draw.line([tuple(p) for p in self.gate],fill="#425565",width=3)
        if chip:
            label(draw,(self.box[2]-125,self.box[1]+35),*chip)

    def car(self,draw,state,color):
        perimeter=car_corners(state)[[0,1,3,2]]
        polygon=self.transform(perimeter)
        draw.polygon([tuple(p) for p in polygon],fill=color,outline=PLAIN,width=2)
        nose=self.transform((perimeter[2]+perimeter[3])/2)
        center=self.transform(state[:2])
        draw.line([tuple(center),tuple(nose)],fill=PLAIN,width=2)

    def run(self,draw,trace,t,color):
        idx=phase_at(trace,t)
        for index,(id_,tone) in enumerate((("rival",GRAY),("ego",color))):
            states=trace[id_]
            station=trace["stations"][:idx+1,1-index]
            visible=(station>=self.start)&(station<=self.end)
            points=self.transform(states[:idx+1,:2][visible])
            if len(points)>1:
                if id_=="rival":
                    dashed(draw,[tuple(p) for p in points],tone,width=2,period=5)
                else:
                    draw.line([tuple(p) for p in points],fill=tone,width=3,joint="curve")
            self.car(draw,pose_at(trace["t"],states,t),tone)


def chart(draw,traces,t,x_range,y_range,signal,title,events=None,levels=(),shade=None):
    outer=(55,650,1545,868)
    draw.rounded_rectangle(outer,radius=20,fill=PLAIN,outline=LINE,width=2)
    text(draw,(77,668),title,20,INK,True)
    text(draw,(1508,671),"仿真时间 (s)",16,MUTED,anchor="rt")
    x0,y0,x1,y1=114,706,1511,827
    a,b=x_range
    c,d=y_range
    X=lambda v:x0+(np.asarray(v)-a)*(x1-x0)/(b-a)
    Y=lambda v:y1-(np.asarray(v)-c)*(y1-y0)/(d-c)
    if shade:
        start,end,fill=shade
        draw.rectangle((X(max(start,a)),y0,X(min(end,b)),y1),fill=fill)
    for level in np.linspace(c,d,4):
        draw.line((x0,Y(level),x1,Y(level)),fill=LINE,width=1)
        text(draw,(102,Y(level)),f"{level:.1f}",15,MUTED,anchor="rm")
    for level in np.linspace(a,b,5):
        draw.line((X(level),y0,X(level),y1),fill=LINE,width=1)
        text(draw,(X(level),844),f"{level:.1f}",15,MUTED,anchor="mt")
    for level,caption in levels:
        draw.line((x0,Y(level),x1,Y(level)),fill="#92a3b2",width=2)
        if caption:
            text(draw,(x0+8,Y(level)-4),caption,15,MUTED,anchor="lb")
    for when,caption in events or []:
        if a<=when<=b:
            draw.line((X(when),y0,X(when),y1),fill=TEAL,width=2)
            if caption:
                text(draw,(X(when)+5,y0+4),caption,16,TEAL)
    for color,trace in traces:
        tt=trace["t"]
        values=signal(trace)
        keep=(tt>=a)&(tt<=t+1e-7)
        xx,yy=X(tt[keep]),Y(np.clip(values[keep],c,d))
        if len(xx)>1:
            draw.line([tuple(p) for p in np.c_[xx,yy]],fill=color,width=3,joint="curve")
    if a<=t<=b:
        draw.line((X(t),y0,X(t),y1),fill="#435563",width=1)


def result_label(result, elapsed, color, label_failed=True):
    if not label_failed or elapsed < result.get("elapsed",10.)-1e-6:
        return None
    status=result["status"]
    if result["success"]:
        return (f"成功 {result['elapsed']:.2f} s",GREEN,"#e2f2e9",19,150)
    phrase={"road":"越界","contact":"接触","timeout":"到时未超车","sector_end":"段末未超车"}.get(status,status)
    return (phrase,FAIL if status in ("road","contact") else MUTED,"#f4e9e6",19,150)


def main_card(rows, summary, index):
    image=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(image)
    header(d,"主实验 · lkarting","不同起点和车距下的超车结果",
           "各方法使用相同车模、初态和对手轨迹。完整领先保持 0.40 s 后，当前场次立即结束。")
    d.rounded_rectangle((55,150,752,829),radius=23,fill=PLAIN,outline=LINE,width=2)
    d.rounded_rectangle((782,150,1545,829),radius=23,fill=PLAIN,outline=LINE,width=2)
    text(d,(81,176),"有效超车数",27,INK,True)
    eligible=max(v["evaluated"] for v in summary.values())
    names=[k for k in METHOD_NAMES if k in summary]
    for i,name in enumerate(names):
        y=245+i*83
        color=RED if name=="drift_race" else BLUE if name=="open_nlp" else GRAY
        item=summary[name]
        n=item["successes"]
        text(d,(84,y),METHOD_NAMES[name],23,color, name=="drift_race")
        text(d,(720,y+1),f"{n} / {item['evaluated']}",23,color,True,"rt")
        d.rounded_rectangle((85,y+39,718,y+52),radius=6,fill="#e8eef3")
        if n:
            bar=min(1,index/(FPS*1.1))*n/max(1,eligible)
            d.rounded_rectangle((85,y+39,85+633*bar,y+52),radius=6,fill=color)
    text(d,(812,176),"Drift+Race 逐场结果",27,INK,True)
    starts=sorted({row["start"] for row in rows})
    gaps=sorted({row["gap"] for row in rows})
    lookup={(r["start"],r["gap"]):r["methods"].get("drift_race") for r in rows}
    text(d,(824,232),"起点 (m)",19,MUTED)
    text(d,(1440,197),"起步落后 (m)",19,MUTED,anchor="rt")
    for j,gap in enumerate(gaps):
        text(d,(1010+j*135,232),f"{gap:.2f}",21,MUTED,anchor="mt")
    for i,position in enumerate(starts):
        y=282+i*78
        text(d,(905,y+22),f"{position:.2f}",22,MUTED,anchor="rm")
        for j,gap in enumerate(gaps):
            x=949+j*135
            value=lookup[(position,gap)]
            success=value is not None and value["success"]
            shade="#e4f3eb" if success else "#ebeff3"
            d.rounded_rectangle((x,y,x+122,y+49),radius=8,fill=shade)
            tag=(f"{value['elapsed']:.2f} s" if success else
                 "未超车" if value is not None else "无效对手")
            text(d,(x+61,y+25),tag,19,GREEN if success else MUTED,True,"mm")
    text(d,(813,780),"格中时间为首次确认超车的时间。",19,MUTED)
    return image


def render_match(bend,row,methods,traces,t,chapter,caption):
    image=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(image)
    header(d,chapter,caption,
           f"起点 s = {row['start']:.2f} m   ·   初始落后 {row['gap']:.2f} m   ·   对手仅使用抓地跑法")
    horizon=max(trace["t"][-1] for trace in traces.values())+.10
    colors=(RED,BLUE)
    for box,key,color in zip(TRACKS,methods,colors):
        trace=traces[key]
        p=CoursePanel(bend,box,47.4,start=min(31.4,row["start"]-.55),end=48.95)
        p.backdrop(d,METHOD_NAMES[key],color,result_label(row["methods"][key],t,color))
        p.run(d,trace,min(t,trace["t"][-1]),color)
    text(d,(1515,112),f"灰色车为对手  ·  {t:.2f} s",19,MUTED,True,"rt")
    chart(d,[(color,traces[m]) for m,color in zip(methods,colors)],t,(0,horizon),
          (-max(1.4,row["gap"]+.30),1.25),lambda tr:tr["stations"][:,0]-tr["stations"][:,1],
          "自车与对手的进度差 (m)",levels=((0.,None),(.52,"完整领先门槛 +0.52 m")))
    return image


def perception_frame(bend,row,traces,t):
    image=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(image)
    patch=row["patch"]
    notice=row["notice_s"]
    header(d,"具身感知 · 路面信息更新","发现前方低附着后，重新规划超车",
           f"真值路段 {patch['start']:.2f}–{patch['end']:.2f} m   ·   μ {patch['nominal']:.2f} → {patch['low']:.2f}   ·   {notice:.2f} s 接收地图更新")
    for box,mode,color in zip(TRACKS,("informed","stale"),(RED,BLUE)):
        outcome=row[mode]
        trace=traces[mode]
        p=CoursePanel(bend,box,47.4,patch)
        chip=result_label({**outcome,"elapsed":trace["t"][-1]},t,color)
        if chip is None:
            current= t>=notice and mode=="informed"
            chip=("已更新 μ" if current else "名义 μ 0.75",TEAL,"#e0f2f4",19,150)
        p.backdrop(d,"更新地图" if mode=="informed" else "沿用旧地图",color,chip)
        p.run(d,trace,min(t,trace["t"][-1]),color)
    text(d,(1515,112),f"灰色车为对手  ·  {t:.2f} s",19,MUTED,True,"rt")
    chart(d,[(RED,traces["informed"]),(BLUE,traces["stale"])],t,
          (0,max(tr["t"][-1] for tr in traces.values())+.10),(1.6,5.1),lambda tr:tr["ego"][:,3],
          "自车速度 (m/s)  ·  两组在收到通知前使用同一轨迹与控制",
          events=[(notice,"附着信息到达")])
    return image


def recovery_frame(bend,row,traces,t):
    image=Image.new("RGB",(W,H),BG)
    d=ImageDraw.Draw(image)
    shock=row["shock_time"]
    closed=row["branches"]["feedback"]
    header(d,"具身控制 · 超车后保持与恢复","扰动后维持可控漂移，再回到稳定包络",
           f"{shock:.3f} s 施加同一扰动   ·   横摆角速度 {row['delta_yaw_rate']:+.2f} rad/s"
           f"   ·   侧偏角 {row['delta_beta_deg']:+.2f}°")
    for box,mode,color in zip(TRACKS,("feedback","open"),(RED,BLUE)):
        p=CoursePanel(bend,box,47.4,start=36.1,end=49.2)
        trace=traces[mode]
        if mode=="feedback":
            phase="超车后" if t<shock else "反馈维持漂移" if t<closed["drift_end_s"] else (
                "回到稳定包络" if t>=closed["recovery_s"] else "收漂")
            chip=(phase,GREEN,"#e4f2ed",19,164)
        else:
            phase="已越界" if t>=trace["t"][-1] else "沿用原控制"
            chip=(phase,FAIL,"#f4e9e6",19,150)
        p.backdrop(d,"漂移参考反馈" if mode=="feedback" else "开环对照",color,chip)
        p.run(d,trace,min(t,trace["t"][-1]),color)
    text(d,(1515,112),f"灰色车为对手  ·  {t:.2f} s",19,MUTED,True,"rt")
    chart(d,[(RED,traces["feedback"]),(BLUE,traces["open"])],t,
          (2.35,4.18),(-39.,13.),lambda tr:np.rad2deg(tr["ego"][:,5]),
          "自车侧偏角 (°)  ·  反馈维持漂移约 0.46 s，随后收敛",
          events=[(shock,"同一扰动"),(closed["recovery_s"],"恢复")],
          levels=((-8.,"−8°"),(8.,None)),
          shade=(closed["drift_start_s"],closed["drift_end_s"],"#f4e9e7"))
    return image


def render(root,output):
    comparison=root/"final"
    main_dir=comparison
    summary=read(comparison/"summary.json")
    rows=sorted([read(path) for path in comparison.glob("s[0-9]*.json")],key=lambda row:(row["start"],row["gap"]))
    by_id={r["id"]:r for r in rows}
    first=by_id["s33.00_gap0.65"]
    second=max((row for row in rows if row["start"]!=first["start"] and row["gap"]>=1.15
                and row["methods"].get("drift_race",{}).get("success")
                and not row["methods"].get("open_nlp",{}).get("success")),
               key=lambda row:row["gap"])
    mp4=output/"drift_race_study.mp4"
    ffmpeg=["ffmpeg","-y","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
            "-video_size",f"{W}x{H}","-framerate",str(FPS),"-i","-","-c:v","libx264",
            "-preset","fast","-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(mp4)]
    bend=Bend()
    chapters=[]
    def chapter(name,begin,end,length,tail,drawer):
        nonlocal count
        chapters.append(dict(name=name,video_start_s=count/FPS))
        frames=round(length*FPS)
        for i in range(frames):
            current=begin+(end-begin)*(i/max(1,frames-1))
            image=drawer(current)
            process.stdin.write(image.tobytes())
            count+=1
        for _ in range(round(tail*FPS)):
            process.stdin.write(image.tobytes())
            count+=1
    count=0
    with subprocess.Popen(ffmpeg,stdin=subprocess.PIPE) as process:
        chapter("主实验统计",0,48,4.7,.8,lambda t:main_card(rows,summary,t))
        scenes=((first,"外线大侧偏完成超车","grip_nlp"),
                (second,"较大初始距离下的超车","open_nlp"))
        for row,title,baseline in scenes:
            modes=("drift_race",baseline)
            traces=dataset(main_dir,row["id"],modes)
            end=max(tr["t"][-1] for tr in traces.values())
            chapter(title,0,end,7.7,1.2,
                    lambda t:render_match(bend,row,modes,traces,t,"主实验 · 同场对比",title))
        env=read(root/"perception"/"surface_00.json")
        traces=dataset(root/"perception","surface_00",("informed","stale"))
        chapter("具身感知与重新规划",0,max(tr["t"][-1] for tr in traces.values()),8.3,1.3,
                lambda t:perception_frame(bend,env,traces,t))
        perturb=read(root/"recovery"/"recovery_01.json")
        traces=dataset(root/"recovery","recovery_01",("feedback","open"))
        chapter("漂移维持与恢复",2.35,max(tr["t"][-1] for tr in traces.values()),8.3,1.65,
                lambda t:recovery_frame(bend,perturb,traces,t))
        process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError("ffmpeg could not render the study")
    (output/"video_chapters.json").write_text(json.dumps(chapters,ensure_ascii=False,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    render(args.results,args.output)


if __name__=="__main__":
    main()
