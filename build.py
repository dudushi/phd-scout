import json, datetime, os, csv, re, html
import numpy as np
import networkx as nx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
R=os.path.dirname(os.path.abspath(__file__)); os.chdir(R)
from zoneinfo import ZoneInfo
TODAY=datetime.datetime.now(ZoneInfo("Europe/Rome")).date()  # never hard-code the date
if os.environ.get("SCOUT_TODAY"): TODAY=datetime.date.fromisoformat(os.environ["SCOUT_TODAY"])
TS=TODAY.isoformat()
def J(f,d=None):
    return json.load(open(f)) if os.path.exists(f) else d
def W(f,o): json.dump(o,open(f,"w"),indent=1,ensure_ascii=False)
D=lambda s: datetime.date.fromisoformat(s) if s else None

# ---------------- data (tonight's verified positions) ----------------
NEW=[
dict(id="bocconi-phd-statistics-machine-learning-2027",title="PhD in Statistics and Machine Learning (Bocconi, annual call; 6 fellowships, 27,000 EUR gross per year)",lab="Department of Computing Sciences / Statistics and Machine Learning PhD programme",institution="Bocconi University",city="Milan",country="Italy",url="https://www.unibocconi.it/en/programs/phd/phd-statistics-and-machine-learning",deadline="2027-02-08",fit=8,chances="Medium",source="other (official Bocconi programme page opened; kind: program call; jobs.ac.uk / academicpositions copies seen via search)",topics=["statistics for ML","Bayesian ML","machine learning","time series"],industrial=False,
topic="Four-year English-language PhD in statistics and machine learning (theory and methods), first cohort starts September 2027; fellowship 27,000 EUR gross per year plus full tuition exemption. The sibling PhD in Computing Sciences and AI reportedly closes on the same date (programme page not confirmed tonight).",
why=["Milan is a tier-0 hub (Kevin's preferred place) and the programme is squarely statistics + ML: Kevin's Bayesian inference (MCMC), GLMs, bootstrap, learning-to-rank and two first-author papers are a good base.","Highly competitive international call with few fellowships (about 6), selection by CV, statement of purpose and research proposal; a 96/110 MSc grade is acceptable but not a standout, so a concrete research proposal and a supervisor in mind matter most.","Gap: Bocconi leans theoretical (statistics / probability), whereas Kevin's record is applied; show the Bayesian and ranking-loss maths."],
emph="Research proposal that links probabilistic learning-to-rank / Bayesian uncertainty (L2R4D, edge reinforcement at DaVynci) to a statistical-learning question; name 1-2 Bocconi faculty."),
dict(id="idemia-telecom-paris-cifre-3d-aware-multi-object-tracking",title="PhD (CIFRE): 3D-Aware Multi-Object Tracking under occlusion (IDEMIA Public Security x Telecom Paris)",lab="IDEMIA Public Security / Telecom Paris (CIFRE)",institution="IDEMIA Public Security / Telecom Paris",city="Paris",country="France",url="https://careers.idemia.com/job/Courbevoie-PhD-3D-Aware-Multi-Object-Tracking-92400/1432662033/",deadline=None,fit=7,chances="Medium",source="LinkedIn job (IDEMIA careers page opened; LinkedIn card 5 days old, 171 applicants)",topics=["computer vision","video / spatio-temporal","transformers"],industrial=True,
topic="CIFRE thesis on end-to-end multi-object tracking (MOTIP2-style query-based transformers) made robust to severe occlusion with amodal and 3D-aware representations, single camera first, multi-camera later; edge-device constraints; publications at top CV / ML venues expected.",
why=["Industrial CIFRE in the Paris area (tier-2 hub), which Kevin rates highly; core is deep learning for vision, so it passes the core rule.","Kevin's dense-prediction and multimodal-fusion work (U-Net / ResUNet, two first-author papers) transfers to transformer vision; asked: DETR-style transformers, detection / tracking or 3D vision, PyTorch. Tracking and 3D geometry are new to him, a learning curve rather than a blocker.","No deadline is stated and 171 applicants had applied on LinkedIn after 5 days, so apply early; CIFRE requires French contract eligibility and the page shows no language requirement."],
emph="PyTorch dense-prediction record, multimodal fusion paper, publications; a short note on how spatial ranking / uncertainty could help identity assignment under occlusion."),
]
for p in NEW: p.setdefault("institution",p["lab"])
CH={"Low":1,"Medium":2,"High":3}

LABS_NEW=[
]
_OLD=[
dict(id="kriege-nils-univie",pi="Nils M. Kriege",lab="Kriege Group (graph learning, FWF-funded GNN project)",institution="University of Vienna",country="Austria",track="A",fit=7,why="Runs a graph-learning group that advertised GNN PhD positions (deadline 20 Nov 2026, now closed; seen via ML-news and the group page). Graph kernels / GNN expressivity complements Kevin's applied R-GCN / NBFNet work at DaVynci.",recent_papers=["recent paper titles not verified tonight; see group page"],page_url="https://kriegegroup.univie.ac.at/open-phd-position/",openings_page="https://kriegegroup.univie.ac.at/open-phd-position/",last_checked=TS,status="call seen closed (20 Nov 2026); watch for next call",topics=["graph ml"],hook="Learning from user feedback on knowledge graphs: expressivity of GNN link predictors under Bayesian edge reinforcement.",city="Vienna",lifecycle="active"),
]

CITY={"Lund University":"Lund","Chalmers University of Technology":"Gothenburg","Robert Bosch GmbH":"Renningen","Delft University of Technology":"Delft","Aarhus University":"Aarhus","Johannes Kepler University Linz":"Linz","Porsche AG":"Stuttgart","University of Copenhagen":"Copenhagen","University Hospital Bonn / University of Bonn":"Bonn","KU Leuven":"Leuven","Radboud University":"Nijmegen","University of Cambridge":"Cambridge","Eindhoven University of Technology":"Eindhoven","Aalborg University":"Copenhagen","TU Munich":"Munich","University of Amsterdam":"Amsterdam","KTH Royal Institute of Technology":"Stockholm","Max Planck Institute for Biogeochemistry, Jena":"Jena","Aarhus University (Roskilde)":"Roskilde","University College Dublin":"Dublin","Munich Center for Machine Learning (TUM + LMU)":"Munich","Tampere University / ELLIS Institute Finland":"Tampere","SUPSI":"Lugano","DFKI":"Heilbronn","Politecnico di Milano":"Milan","SAP Labs France":"Sophia Antipolis","ETH Zurich":"Zurich","Inria Centre at Universite Cote d'Azur":"Sophia Antipolis","University of Vienna":"Vienna","Politecnico di Torino":"Turin","University of Edinburgh":"Edinburgh","Tampere University":"Tampere","Milestone Systems":"Copenhagen","Forschungszentrum Julich":"Julich","Friedrich Schiller University Jena":"Jena","Institute of Science and Technology Austria (ISTA)":"Klosterneuburg","Norwegian University of Science and Technology (NTNU)":"Trondheim","Robert Bosch GmbH (Bosch Research)":"Hildesheim"}

# ---------------- persist state ----------------
seen=J("seen.json",[]); sid={s["id"] for s in seen}|{a["id"] for a in J("archive.json",[])}  # archived ids are never re-added
for p in NEW:
    if p["id"] not in sid:
        seen.append(dict(id=p["id"],title=p["title"],lab=p["lab"],url=p["url"],first_seen=TS,deadline=p["deadline"],fit=p["fit"],chances=p["chances"],country=p["country"],source=p["source"],institution=p["institution"],city=p["city"],topics=p["topics"],industrial=bool(p.get("industrial"))))
for x in seen: x.setdefault("city",CITY.get(x["institution"],"")) if not x.get("city") else None
W("seen.json",seen)
labs=J("labs.json",[]); lid={l["id"] for l in labs}
for l in LABS_NEW:
    if l["id"] not in lid: l["first_seen"]=TS; labs.append(l)
for x in labs:
    if not x.get("city"): x["city"]=CITY.get(x["institution"],"")
W("labs.json",labs)
W("papers.json",[
 dict(id="kevin-l2r4d",title="Learning to Rank in 2D: Differentiable Spatial Prioritization for Deforestation Forecast",year=2026,venue="IEEE JSTARS",url="",authors=["Elezi"],pis=[],topics=["learning-to-rank","remote sensing","computer vision"]),
 dict(id="kevin-fusion",title="Multimodal Fusion for Deforestation Detection",year=2026,venue="ISPRS Annals",url="",authors=["Elezi"],pis=[],topics=["computer vision","remote sensing"])])
src=J("sources.json",[])
S=lambda i,n,u,k,r,h: dict(id=i,name=n,url=u,kind=k,added=TS,last_used=TS,reachable=r,hits_total=h,hits_last_30d=h)
if not src:
    src=[S("linkedin-guest-jobs","LinkedIn guest job search","https://www.linkedin.com/jobs-guest/","LinkedIn job",True,4),
     S("kth-vacancies","KTH vacancies portal (NEW 2026-12-04)","https://www.kth.se/lediga-jobb?l=en","university portal",True,5),
     S("ellis-jobs","ELLIS jobs board","https://ellis.eu/research/jobs","network",True,2),
     S("academictransfer","AcademicTransfer (NL)","https://www.academictransfer.com","national portal",True,2),
     S("mcml-call","MCML PhD matchmaking call","https://mcml.ai/opportunities/","network",True,1),
     S("websearch","WebSearch (general)","","search",True,0),
     S("jobsacuk","jobs.ac.uk","https://www.jobs.ac.uk","aggregator",True,0),
     S("euraxess","EURAXESS","https://euraxess.ec.europa.eu","aggregator",False,0),
     S("jobbnorge","Jobbnorge","https://www.jobbnorge.no","national portal",False,0),
     S("academicpositions","academicpositions.com","https://academicpositions.com","aggregator",False,0),
     S("findaphd","FindAPhD","https://www.findaphd.com","aggregator",False,0),
     S("arxiv-api","arXiv API","http://export.arxiv.org","papers",False,0)]
W("sources.json",src)
lp=J("linkedin_pages.json",[]); 
for x in lp: x["last_checked"]=TS
W("linkedin_pages.json",lp)

W("labs.json",labs)
if not any(c["id"]=="inria-jobs" for c in src): src.append(S("inria-jobs","Inria jobs portal (new channel, run 3)","https://jobs.inria.fr/public/classic/en/offres","institute portal",True,1))
if not any(c["id"]=="ethz-jobs" for c in src): src.append(S("ethz-jobs","ETH Zurich job portal","https://www.jobs.ethz.ch","university portal",True,2))
if not any(c["id"]=="cambridge-network" for c in src): src.append(S("cambridge-network","Cambridge Network jobs board (NEW 2026-12-15)","https://www.cambridgenetwork.co.uk/jobs","aggregator",True,1))
if not any(c["id"]=="ml-news" for c in src): src.append(S("ml-news","ML-news mailing list archive (NEW run 4)","https://groups.google.com/g/ml-news","mailing list",True,0))
if not any(c["id"]=="phdfinder-telegram" for c in src): src.append(S("phdfinder-telegram","phdfinder Telegram feed (NEW 2026-12-05)","https://t.me/s/phdfinder","social feed",True,1))
if not any(c["id"]=="mastodon-phdposition" for c in src): src.append(S("mastodon-phdposition","Mastodon #phdposition RSS (NEW 2026-12-06)","https://mastodon.social/tags/phdposition.rss","social feed",True,0))
if not any(c["id"]=="phd-ai-it" for c in src): src.append(S("phd-ai-it","Italian National PhD in AI portal (NEW 2026-12-07)","https://www.phd-ai.it","national portal",True,0))
if not any(c["id"]=="jobrxiv" for c in src): src.append(S("jobrxiv","jobRxiv (NEW 2026-12-08)","https://jobrxiv.org","job board",True,0))
if not any(c["id"]=="egu-jobs" for c in src):
    src.append(S("egu-jobs","EGU jobs board (NEW tonight)","https://www.egu.eu/jobs/","society job board",True,2))
if not any(c["id"]=="phdfinder-web" for c in src): src.append(S("phdfinder-web","phdfinder.com web feed (NEW 2026-12-17)","https://phdfinder.com","aggregator",True,4))
if not any(c["id"]=="abg-cifre" for c in src): src.append(S("abg-cifre","ABG / CIFRE job boards via search (NEW 2026-12-18)","https://www.abg.asso.fr","national portal",True,1))
if not any(c["id"]=="jobindex-dk" for c in src): src.append(S("jobindex-dk","Jobindex.dk Danish job portal via search (NEW 2026-12-20)","https://www.jobindex.dk","national portal",True,1))
if not any(c["id"]=="irisa-obelix" for c in src): src.append(S("irisa-obelix","IRISA OBELIX team PhD offers via search (NEW 2026-12-19)","https://www-obelix.irisa.fr","lab page",True,1))
if not any(c["id"]=="wasp-positions" for c in src): src.append(S("wasp-positions","WASP positions board (NEW 2026-12-23)","https://wasp-sweden.org/opportunities/positions/","society job board",True,2))
if not any(c["id"]=="researchersjob" for c in src): src.append(S("researchersjob","researchersjob.com PhD board (NEW 2026-12-26)","https://researchersjob.com","aggregator",True,1))
if not any(c["id"]=="miccai-jobs" for c in src): src.append(S("miccai-jobs","MICCAI Society job board (NEW 2026-12-25)","https://miccai.org/job/","society job board",True,1))
if not any(c["id"]=="eurasip-jobs" for c in src): src.append(S("eurasip-jobs","EURASIP jobs board (NEW 2026-12-24)","https://jobs.eurasip.org","society job board",True,0))
if not any(c["id"]=="everyphd" for c in src): src.append(S("everyphd","everyPhD / phdscanner aggregators (NEW 2026-12-22)","https://everyphd.com","aggregator",True,0))
for c in src:
    if c["id"] in("everyphd","egu-jobs","abg-cifre","linkedin-guest-jobs","websearch","phdfinder-telegram","uva-werkenbij","mastodon-phdposition","ellis-jobs","eurasip-jobs","academictransfer"): c["last_used"]=TS
W("sources.json",src)
open_pos=[s for s in seen if not s["deadline"] or D(s["deadline"])>=TODAY]
open_pos.sort(key=lambda s:(-s["fit"],s["deadline"] or "9999"))
def dl(s): return s["deadline"] or "not stated"
# Kevin's place/type preference (hubs.json): ordering and highlighting only, never changes fit, never hides a position.
import sys; sys.path.insert(0,os.path.join(R,"tools")); import prefs as _pf
PREF=_pf.compute(seen+J("archive.json",[])+labs,J("geo.json",{"cities":{}}),J("hubs.json",{"hubs":{},"in_km":25,"near_km":70}))
json.dump(PREF,open("prefs.json","w"),indent=1,ensure_ascii=False)
def where(x): return _pf.label(PREF.get(x["id"]))
preferred=[s for s in open_pos if PREF.get(s["id"],{}).get("pref")]
def days(s): return (D(s["deadline"])-TODAY).days if s["deadline"] else None
closing=[s for s in open_pos if s["deadline"] and days(s)<=14]; closing.sort(key=lambda s:s["deadline"])
def link(s): return f"[link]({s['url']})"
def ptable(rows):
    o="| Fit | Chances | Title | Lab / PI | City | Country | Where / type | Deadline | Source | Link |\n|---|---|---|---|---|---|---|---|---|---|\n"
    for s in rows: o+=f"| {s['fit']} | {s['chances']} | {s['title']} | {s['lab']} | {s.get('city','')} | {s['country']} | {where(s)} | {dl(s)} | {s['source']} | {link(s)} |\n"
    return o
live=[l for l in labs if l.get("lifecycle")!="dormant"]; dormant=[l for l in labs if l.get("lifecycle")=="dormant"]
labsA=sorted([l for l in live if l["track"]=="A"],key=lambda l:-l["fit"]); labsB=sorted([l for l in live if l["track"]=="B"],key=lambda l:-l["fit"])
def lstat(l):
    pc=l.get("past_calls",[])
    return (f"WATCH ({len(pc)} past call{'s' if len(pc)!=1 else ''}: "+"; ".join(c["title"][:40]+" ("+str(c.get("deadline"))+")" for c in pc)+"). " if l.get("lifecycle")=="watch" else "")+l["status"]
def ltable(rows):
    o="| Fit | PI | Lab | Institution | City | Country | Why | Recruiting? | Cold-email hook |\n|---|---|---|---|---|---|---|---|---|\n"
    for l in rows: o+=f"| {l['fit']} | [{l['pi']}]({l['page_url']}) | {l['lab']} | {l['institution']} | {l.get('city','')} | {l['country']} | {l['why']} | {lstat(l)} | {l['hook']} |\n"
    return o
top10="\n".join(f"{i+1}. **{l['pi']}** ({l['institution']}, fit {l['fit']}): {l['hook']}" for i,l in enumerate(sorted(live,key=lambda l:-l["fit"])[:10]))
open("TRACKER.md","w").write(f"# Open positions (updated {TS})\n\n"+ptable(open_pos))
open("LABS.md","w").write(f"# Labs and professors (updated {TS})\n\n## Top 10 to email this month\n{top10}\n\n## Track A: on my path\n{ltable(labsA)}\n## Track B: new strong fit\n{ltable(labsB)}\n"+(f"\n## Dormant (kept, not shown in README)\n{ltable(dormant)}" if dormant else ""))

# ---------------- plots ----------------
# STYLE SPEC: font 10 / ticks 9 / legend 8.5 / annotations >= 8.5 / graph labels >= 7.5; dark #0d1117. Nightly runs must keep this.
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["CMU Serif","Computer Modern Roman","DejaVu Serif"],"font.size":10,"axes.labelsize":10,"axes.titlesize":11,"xtick.labelsize":9,"ytick.labelsize":9,"axes.linewidth":.6,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"figure.facecolor":"#0d1117","axes.facecolor":"#0d1117","savefig.facecolor":"#0d1117","savefig.edgecolor":"#0d1117","savefig.transparent":False,"text.color":"#e6edf3","axes.labelcolor":"#e6edf3","axes.titlecolor":"#e6edf3","axes.edgecolor":"#8b949e","xtick.color":"#8b949e","ytick.color":"#8b949e","xtick.labelcolor":"#e6edf3","ytick.labelcolor":"#e6edf3","grid.color":"#30363d","grid.alpha":.6,"legend.fontsize":8.5,"legend.frameon":True,"legend.facecolor":"#161b22","legend.edgecolor":"#30363d","legend.labelcolor":"#e6edf3"})
PAL=dict(A="#58a6ff",B="#d29922",pos="#ff7b72",gray="#8b949e")
import itertools
CC=dict(zip(sorted({s["country"] for s in seen}|{l["country"] for l in labs}),itertools.cycle(["#58a6ff","#d29922","#3fb950","#f778ba","#a371f7","#ff7b72","#79c0ff","#56d364"])))
SHORT={"Munich Center for Machine Learning":"MCML","KTH Royal Institute of Technology":"KTH","University of Amsterdam":"UvA","ETH Zurich":"ETH","Aarhus University":"Aarhus","University College Dublin":"UCD","Technical University of Munich":"TUM","TU Munich":"TUM"}
def short(n):
    n=n.split(",")[0].strip()
    for k,v in SHORT.items():
        if n.startswith(k) or (len(n)>=12 and k.startswith(n)): return v
    if len(n)<=14: return n
    out=""
    for w in n.split():
        if len((out+" "+w).strip())>14: break
        out=(out+" "+w).strip()
    return out or n[:14]
def save(fig,n,note=None,ax=None):
    if note: fig.text(.99,.01,note,ha="right",fontsize=8.5,color="#8b949e",style="italic")
    fig.tight_layout(); fig.savefig(f"figures/{n}.svg"); fig.savefig(f"figures/{n}.png"); plt.close(fig)
few="few data so far" if len(seen)<10 else None
# 1 fit distribution
fig,ax=plt.subplots(figsize=(6.5,3.0)); bins=np.arange(0.5,10.6,1)
for lab,vals,c in [("positions",[s["fit"] for s in open_pos],PAL["pos"]),("labs Track A",[l["fit"] for l in labsA],PAL["A"]),("labs Track B",[l["fit"] for l in labsB],PAL["B"])]:
    if not vals: continue
    ax.hist(vals,bins=bins,alpha=.45,color=c,label=f"{lab} (n={len(vals)})")
    if len(set(vals))>1:
        xs=np.linspace(.5,10.5,200); bw=1.0; k=sum(np.exp(-.5*((xs-v)/bw)**2) for v in vals)/(len(vals)*bw*np.sqrt(2*np.pi)); ax.plot(xs,k*len(vals),color=c,lw=1)
ax.set_xlabel("fit score"); ax.set_ylabel("count"); ax.legend(); ax.set_xticks(range(1,11)); save(fig,"fit_distribution",few)
# 2 deadlines
fig,ax=plt.subplots(figsize=(6.5,3.5))
dp=[s for s in open_pos if s["deadline"]]
for s in dp: ax.scatter(D(s["deadline"]),s["fit"],s=30*CH[s["chances"]]**1.6,color=CC[s["country"]],alpha=.8,edgecolor="#0d1117",lw=.4)
ax.axvline(TODAY,color="#e6edf3",lw=.6,ls="--"); ax.text(TODAY,10.3,"today",fontsize=8.5,ha="center")
for i,s in enumerate(sorted(dp,key=lambda s:-s["fit"])[:5]): ax.annotate(short(s["institution"]),(D(s["deadline"]),s["fit"]),xytext=(4,4+6*(i%2)),textcoords="offset points",fontsize=8.5)
for c,col in CC.items():
    if any(s["country"]==c for s in dp): ax.scatter([],[],color=col,label=c,s=18)
ax.set_ylim(0,10.8); ax.set_ylabel("fit"); ax.set_xlabel("deadline (marker size = chances L/M/H)"); ax.legend(ncol=3); fig.autofmt_xdate(); save(fig,"deadlines",few)
# 4 by country
cp=Counter(s["country"] for s in open_pos); cl=Counter(l["country"] for l in labs); cs=sorted(set(cp)|set(cl),key=lambda c:-(cp[c]+cl[c]))
fig,ax=plt.subplots(figsize=(6.5,2.8)); y=np.arange(len(cs)); ax.barh(y-.2,[cp[c] for c in cs],.4,color=PAL["pos"],label="open positions"); ax.barh(y+.2,[cl[c] for c in cs],.4,color=PAL["A"],label="labs")
ax.set_yticks(y); ax.set_yticklabels(cs); ax.invert_yaxis(); ax.legend(); save(fig,"by_country",few)
# 5 growth
dates=sorted({s["first_seen"] for s in seen}|{l.get("first_seen",TS) for l in labs}|{c["added"] for c in src})
def cum(items,key): return [sum(1 for i in items if key(i)<=d) for d in dates]
fig,ax=plt.subplots(figsize=(6.5,2.8)); xs=[D(d) for d in dates]
for lab,v,c in [("positions",cum(seen,lambda s:s["first_seen"]),PAL["pos"]),("labs",cum(labs,lambda l:l.get("first_seen",TS)),PAL["A"]),("channels",cum(src,lambda s:s["added"]),PAL["B"])]: ax.plot(xs,v,marker="o",ms=3,lw=1,color=c,label=lab)
ax.legend(); ax.set_ylabel("cumulative"); fig.autofmt_xdate(); save(fig,"growth","few data so far" if len(dates)<3 else None)

# ---------------- graph ----------------
TOP=["graph ML","computer vision","remote sensing","learning-to-rank","Bayesian ML","time series"]
tmap={"graph ml":"graph ML","computer vision":"computer vision","remote sensing":"remote sensing","learning-to-rank":"learning-to-rank","bayesian ml":"Bayesian ML","time series":"time series"}
G=nx.Graph(); K="Kevin"; G.add_node(K,type="kevin",label="Kevin",url="",fit=10,title="Kevin Elezi")
for t in TOP: G.add_node("T:"+t,type="topic",label=t,url="",fit=0,title="topic"); G.add_edge(K,"T:"+t,weight=2)
papers=J("papers.json")
for p in papers:
    G.add_node("P:"+p["id"],type="paper",label=p["title"][:30],url=p["url"],fit=0,title=f"{p['title']} ({p['venue']} {p['year']})"); G.add_edge(K,"P:"+p["id"],weight=2)
    for t in p["topics"]:
        tt=tmap.get(t.lower(),t)
        if "T:"+tt not in G: G.add_node("T:"+tt,type="topic",label=tt,url="",fit=0,title="topic")
        G.add_edge("P:"+p["id"],"T:"+tt,weight=1)
for l in labs:
    n="L:"+l["id"]; G.add_node(n,type="pi"+l["track"],label=l["pi"],url=l["page_url"],fit=l["fit"],title=f"{l['pi']} - {l['institution']} (fit {l['fit']}, {l['status']})")
    for t in l["topics"]:
        tt=tmap.get(t.lower(),t)
        if "T:"+tt not in G: G.add_node("T:"+tt,type="topic",label=tt,url="",fit=0,title="topic")
        G.add_edge(n,"T:"+tt,weight=1)
    i="I:"+l["institution"]; G.add_node(i,type="institution",label=l["institution"],url="",fit=0,title=l["institution"]); G.add_edge(n,i,weight=1)
for s in open_pos:
    n="O:"+s["id"]; G.add_node(n,type="position",label=s["institution"][:24],url=s["url"],fit=s["fit"],title=f"{s['title']} | fit {s['fit']} | chances {s['chances']} | deadline {dl(s)}")
    i="I:"+s["institution"]; G.add_node(i,type="institution",label=s["institution"],url="",fit=0,title=s["institution"]); G.add_edge(n,i,weight=1)
    for t in s["topics"]:
        tt=tmap.get(t.lower(),t)
        if "T:"+tt not in G: G.add_node("T:"+tt,type="topic",label=tt,url="",fit=0,title="topic")
        G.add_edge(n,"T:"+tt,weight=1)
    for l in labs:  # position-PI link when the PI's page is the posting
        if l["page_url"]==s["url"] or l["openings_page"]==s["url"]: G.add_edge(n,"L:"+l["id"],weight=2)
pr=nx.pagerank(G,personalization={K:1},weight="weight"); 
try: ev=nx.eigenvector_centrality_numpy(G,weight="weight")
except Exception: ev=nx.pagerank(G,weight="weight")
bt=nx.betweenness_centrality(G); cl_=nx.closeness_centrality(G); dist=nx.single_source_shortest_path_length(G,K)
comms=nx.community.louvain_communities(G,seed=0,weight="weight"); cid={n:i for i,c in enumerate(comms) for n in c}
with open("graph/metrics.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["node","type","label","degree","weighted_degree","betweenness","closeness","eigenvector","dist_from_kevin","community","reach_ppr"])
    for n,d in G.nodes(data=True): w.writerow([n,d["type"],d["label"],G.degree(n),G.degree(n,weight="weight"),round(bt[n],4),round(cl_[n],4),round(ev[n],4),dist.get(n,""),cid[n],round(pr[n],5)])
COL=dict(kevin="#e6edf3",topic="#8b949e",paper="#3fb950",institution="#484f58",position="#ff7b72",piA="#58a6ff",piB="#d29922")
CPAL=["#58a6ff","#d29922","#3fb950","#f778ba","#a371f7","#79c0ff","#ff7b72"]
nodes=[]; edges=[]
for n,d in G.nodes(data=True):
    nodes.append(dict(id=n,label=d["label"],color=dict(background=COL[d["type"]],border=CPAL[cid[n]%7]),borderWidth=3,size=8+260*pr[n]**.8 if d["type"]!="kevin" else 30,title=f"{d['title']}\ntype: {d['type']}  community: {cid[n]}\nPPR {pr[n]:.4f}  betweenness {bt[n]:.3f}  degree {G.degree(n)}",url=d["url"],shape="star" if d["type"]=="kevin" else ("box" if d["type"]=="position" else "dot"),font=dict(face="serif",size=11)))
for a,b,d in G.edges(data=True): edges.append(dict(from_=a,to=b,value=d["weight"]))
W("graph/graph.json",dict(nodes=nodes,edges=[{"from":e["from_"],"to":e["to"],"weight":e["value"]} for e in edges]))
import glob
_v=[p for p in ["/tmp/vis.js"]+sorted(glob.glob("/usr/local/lib/python3*/dist-packages/pyvis/lib/vis-*/vis-network.min.js")+glob.glob("/usr/lib/python3*/site-packages/pyvis/lib/vis-*/vis-network.min.js")) if os.path.exists(p)]
vis=open(_v[0]).read()
gj=json.dumps(dict(nodes=nodes,edges=[dict(**{"from":e["from_"]},to=e["to"],width=e["value"]) for e in edges]))
open("graph/graph.html","w").write(f"""<!doctype html><html><head><meta charset="utf-8"><title>PhD scout graph {TS}</title><style>body{{margin:0;font-family:Georgia,serif;background:#0d1117;color:#e6edf3}}#g{{height:100vh}}#lg{{position:fixed;top:8px;left:8px;background:#161b22;color:#e6edf3;padding:6px 10px;font-size:12px;border:1px solid #30363d}}i{{display:inline-block;width:10px;height:10px;margin-right:4px}}</style></head><body><div id="lg"><b>PhD scout graph {TS}</b> (click node = open URL; border = community)<br>{''.join(f'<i style="background:{c}"></i>{n} ' for n,c in [("Kevin",COL["kevin"]),("topic",COL["topic"]),("paper",COL["paper"]),("institution",COL["institution"]),("position",COL["position"]),("PI Track A",COL["piA"]),("PI Track B",COL["piB"])])}<br>size = personalised PageRank from Kevin</div><div id="g"></div><script>{vis}</script><script>var d={gj};var net=new vis.Network(document.getElementById('g'),{{nodes:new vis.DataSet(d.nodes),edges:new vis.DataSet(d.edges)}},{{physics:{{stabilization:{{iterations:250}},barnesHut:{{gravitationalConstant:-6000,springLength:110}}}},nodes:{{font:{{color:'#e6edf3',size:11}}}},edges:{{color:{{color:'#8b949e'}},smooth:false}},interaction:{{hover:true}}}});net.on('click',function(p){{if(p.nodes.length){{var n=d.nodes.find(x=>x.id==p.nodes[0]);if(n&&n.url)window.open(n.url,'_blank')}}}});</script></body></html>""")
# static graphs
def draw(G,pos,fname,labels_top,figsize,title=None):
    fig,ax=plt.subplots(figsize=figsize); ax.axis("off")
    nx.draw_networkx_edges(G,pos,ax=ax,alpha=.35,width=.5,edge_color="#8b949e")
    for t in COL:
        ns=[n for n in G if G.nodes[n]["type"]==t]
        if ns: nx.draw_networkx_nodes(G,pos,nodelist=ns,ax=ax,node_color=COL[t],node_size=[30+max(G.nodes[n]["fit"],1)*22 if t!="kevin" else 500 for n in ns],edgecolors=[CPAL[cid[n]%7] if n in cid else "#e6edf3" for n in ns],linewidths=1,node_shape="*" if t=="kevin" else ("s" if t=="position" else "o"))
    nx.draw_networkx_labels(G,pos,{n:short(G.nodes[n]["label"])[:26] if G.nodes[n]["type"]=="position" else G.nodes[n]["label"][:26] for n in labels_top},font_size=7.5,font_family="serif",font_color="#e6edf3",ax=ax)
    for t,l in [("piA","PI Track A"),("piB","PI Track B"),("position","open position"),("topic","topic"),("paper","paper")]: ax.scatter([],[],color=COL[t],label=l,s=14)
    ax.legend(loc="lower left",ncol=2); fig.tight_layout(); fig.savefig(f"figures/{fname}.svg"); fig.savefig(f"figures/{fname}.png"); plt.close(fig)
pos=nx.kamada_kawai_layout(G)
topn=[n for n,_ in sorted(pr.items(),key=lambda x:-x[1]) if G.nodes[n]["type"]!="institution"][:15]
draw(G,pos,"proposals_graph",topn,(6.5,6.8))
H=G.subgraph([n for n in G if G.nodes[n]["type"]!="institution"]).copy()
for n in H: pass
pos2=nx.spring_layout(H,seed=1,k=.6,weight="weight")
draw(H,pos2,"kevin_graph",[n for n in H if H.nodes[n]["type"] in("kevin","topic","piA","piB")],(6.5,6.2))

# ---------------- insights ----------------
lbl=lambda n:G.nodes[n]["label"]
cand=[n for n in G if G.nodes[n]["type"] in("piA","piB","position")]
t10=sorted(cand,key=lambda n:-pr[n])[:10]
brk=sorted([n for n in G if G.nodes[n]["type"] in("piA","piB")],key=lambda n:-bt[n])[:5]
ins="**Top 10 PIs / positions by personalised PageRank (best connected to Kevin):**\n"+"\n".join(f"{i+1}. {lbl(n)} ({G.nodes[n]['type']}, PPR {pr[n]:.3f})" for i,n in enumerate(t10))
ins+="\n\n**Top 5 brokers (betweenness) among PIs (bridge several of Kevin's topics; good cold-email targets):**\n"+"\n".join(f"- {lbl(n)} ({bt[n]:.3f})" for n in brk)
ins+="\n\n**Communities:**\n"
for i,c in enumerate(comms):
    tp=[lbl(n) for n in c if G.nodes[n]["type"]=="topic"]; mem=[lbl(n) for n in c if G.nodes[n]["type"] in("piA","piB","position")]
    ins+=f"- C{i}: topics {', '.join(tp) or '-'}; members: {', '.join(mem[:8]) or '-'}\n"
kc=cid[K]; ins+="\n**Positions whose lab sits in Kevin's own community:** "+(", ".join(lbl(n) for n in cand if G.nodes[n]["type"]=="position" and cid[n]==kc) or "none")+"\n"

# ---------------- digest + README ----------------
for l in LABS_NEW: l["city"]=CITY.get(l["institution"],"")
newlabsA=[l for l in LABS_NEW if l["track"]=="A"]; newlabsB=[l for l in LABS_NEW if l["track"]=="B"]
def pos_md(s,p):
    return f"### {p['title']}\n- **Lab / PI:** {p['lab']}; {p['institution']}, {p['city']}, {p['country']}\n- **Link:** {p['url']} | **Deadline:** {dl(s)} | **Source:** {p['source']}\n- **Topic:** {p['topic']}\n- **Fit {p['fit']}/10, chances {p['chances']}:**\n"+"".join(f"  - {w}\n" for w in p["why"])+f"- **Emphasise:** {p['emph']}\n\n"
byid={p["id"]:p for p in NEW}
HEAD="**2 new positions, 0 new labs. New channel: researchersjob.com (reachable; mirrors PI LinkedIn posts; 1 hit, the Galway NLP post, kept as an unverified lead). Archived tonight: 0. Labs now on watch: 0. Blocked: LinkedIn 429/999 on 6 of 44 list requests; Jobbnorge search 404, VUB and academicpositions (Cloudflare) not fetchable, EURAXESS / jobs.ac.uk / findaphd only through search.**\n\n"
dig=f"# PhD digest {TS}\n\n"+HEAD+"""## Action needed today
- **Four calls close on 2026-12-31 (5 days):** Telecom Paris SIGMA (fit 8), Scads.AI Leipzig (fit 7, rolling, apply by email), Tampere multimodal (fit 6), PoliMi online learning (already applied). Then TUM Buchholz 2027-01-01 (fit 8), Uppsala 2027-01-04, Copenhagen 2027-01-05, Radboud MetaBayes 2027-01-07 (fit 8), ISTA 2027-01-08 (portal re-checked tonight: open, 8 Jan 15:00 CET, referees by 12 Jan).
- PoliMi DADS FEDiscovery (planned) closes 2027-01-14: CV, letter, transcripts, email both supervisors.
- New and early: Bocconi Statistics and ML (Milan) closes 2027-02-08 and needs a research proposal, so start drafting in January.

## Closing soon (<=14 days)
"""+"".join(f"- **{s['deadline']}** ({days(s)} d): {s['title']} ({s['institution']}, {s.get('city','')}) fit {s['fit']}, {s['url']}\n" for s in closing)+"""
## New positions (by fit)
"""+"".join(pos_md(x,byid[x["id"]]) for x in sorted(seen,key=lambda x:-x["fit"]) if x["id"] in byid)+"""
## Known lab now hiring
None of the labs on watch opened a new call tonight. Re-checked due labs: Giraldo (Telecom Paris SIGMA, still open to 2026-12-31), ISTA PIs (central call open), Iosifidis (Tampere, deadline 2026-12-31).

## New labs on your path (Track A)
None added tonight (no PI could be verified on an official page with recent papers; shortfall against the 3 to 5 target).

## New directions to consider (Track B)
None added tonight.

## Archived tonight
Nothing archived (lifecycle.py: no deadline passed since yesterday).

## My applications
UvA symmetries, MCML matchmaking, SAP CIFRE, PoliMi online learning: applied, no news found tonight; follow-ups 2027-01-06. PoliMi DADS FEDiscovery: planned, deadline 2027-01-14. Like your SAP CIFRE application: the new IDEMIA x Telecom Paris CIFRE (industrial, Paris area). Like your applications at Milan: Bocconi Statistics and ML.

## Annual programmes
Checked tonight (10): ISTA (open, 8 Jan 2027), Bocconi Statistics and ML (open, 8 Feb 2027, added as position), Edinburgh AI4BI CDT (open, 20 Jan 2027, 13:00 UK), NERC GW4+ (page up, deadline 7 Jan), ELLIS PhD (closed, portal shut), PoliMi (calls page up; the ELLIS Milan Responsible AI ad says closed, apply by 15 Dec), PoliTo (cycle 42 sessions 1 Nov 2026, 1 Mar 2027, 1 Jun 2027 from the bando; free-topic funded slots, minimum 95/110), UniTo (XLII deadline passed), TUM MDSI, Pioneer Centre (DARA fellowships page lists supervisors open to applicants; deadlines per supervisor).

## Unverified leads (not in the table)
- NMBU (Aas, Norway): PhD in Multi-Source Remote Sensing and AI for Land Resource Monitoring, Dept of Geomatics, deadline 2027-01-31, 550,800 NOK, 3 years (phdfinder copy opened with full text; Jobbnorge original not found). Topics: multimodal RS fusion, satellite image time series: fit about 8 if open. Requires an MSc in geomatics / RS / data science with geomatics, grade B or better in the Norwegian scale: check eligibility. Not a hub city.
- University of Galway OLLMHOR: 2 PhDs in NLP for under-resourced languages (morphology-aware tokenisation; neurosymbolic synthetic data), 25,000 EUR per year, deadline 2027-01-22, apply by email to Prof. John McCrae (LinkedIn post via researchersjob; official page not found). Tokenisation links to Kevin's non-uniform tokenisation work; fit about 6.
- Turku multilingual LLM synthetic data PhD (deadline 2027-01-25), KIT AI for CAD (GNN, 2027-01-17), Chalmers math sciences (5 posts) and Chalmers data science infectious disease, NEC Labs Europe MSCA GenAI for mobile networks (2027-01-15), Aalto / DTU Compute MSCA datacenter fleet forecasting (AEGIS network), Luleå robotics and AI, Volvo CE industrial PhD AI for cybersecurity (Eskilstuna, LinkedIn only), Huawei Munich neural video coding PhD: seen as LinkedIn cards or aggregator copies, official pages not opened.
- Checked and closed: PoliMi ELLIS Responsible AI (closed 15 Dec), VUB CoRDS explainable RL (closed 30 Nov), UvA Bayesian statistics and DL was already tracked.

## New channel tonight
researchersjob.com: reachable, mirrors PI LinkedIn posts with the original text; 1 hit (Galway NLP post, unverified). 

## Coverage
Web searches: 13 (IDEMIA CIFRE, EO foundation models, PoliTo bando, GNN PhD January, Innovation Fund Denmark industrial PhD, Milan / Turin, ML for materials / weather, NLP / LLM, MSCA doctoral networks, UvA Bayesian, NMBU, Bocconi, VUB) plus about 20 page fetches. Shortfall: 13 searches against the minimum 15 (offset by fetches); the 4 other-domain searches (materials / weather, NLP, medical via LinkedIn, MSCA) were done. Programme pages checked: 10. ELLIS-unit institutions: only Milan (via ELLIS ad) and Tampere, Leipzig re-checks; unit_rotation not advanced (shortfall). Aggregators reached: LinkedIn guest (44 list requests, 6 blocked, 3 detail), ELLIS jobs, phdfinder, researchersjob, EURAXESS / jobs.ac.uk / academicpositions via search only. Unreachable: academicpositions page (Cloudflare), ai.vub.ac.be (empty), Jobbnorge search (404), IDEMIA deadline not stated.
"""
open(f"digests/{TS}.md","w").write(dig)
apps=J("applications.json",[]); allpos={x["id"]:x for x in J("archive.json",[])+seen}; alllabs={x["id"]:x for x in labs}
def _ap(a): return allpos.get(a.get("id")) or alllabs.get(a.get("id")) or {}
apptab=("| Status | Position / lab | Institution | Deadline | Date | Notes | Scout: next step |\n|---|---|---|---|---|---|---|\n"+"".join(
  f"| **{a.get('status','')}** | {_ap(a).get('title') or _ap(a).get('pi') or a.get('title','')} | {_ap(a).get('institution',a.get('institution',''))} | {_ap(a).get('deadline') or a.get('deadline') or ''} | {a.get('date','')} | {a.get('notes','')} | {(a.get('scout') or {}).get('next_action','')}{' (follow up '+a['scout']['follow_up']+')' if (a.get('scout') or {}).get('follow_up') else ''} |\n" for a in apps)
  +"\nChange a status from the website: tick it in Positions / Labs / Applications and press **Send to scout**.\n") if apps else "_None yet. On the website tick a position or lab and press **Send to scout**._\n"
arch=J("archive.json",[]); recent=sorted(arch,key=lambda a:a.get("archived_on",""),reverse=True)[:8]
archblk=f"{len(arch)} archived positions ([ARCHIVE.md](ARCHIVE.md)). Strong-fit calls (fit >= 7) keep their lab on the watch list.\n\n"+"".join(f"- {a.get('archived_on')}: {a['title']} ({a.get('institution','')}, fit {a.get('fit')}), {a.get('archive_reason')}{' -> lab on watch' if a.get('lab_kept') else ''}\n" for a in recent)
past="\n".join(f"- [{f[:-3]}](digests/{f})" for f in sorted(os.listdir("digests"),reverse=True))
chtab="| Channel | Kind | Reachable | Hits (30d) |\n|---|---|---|---|\n"+"".join(f"| {c['name']} | {c['kind']} | {'yes' if c['reachable'] else 'no'} | {c['hits_last_30d']} |\n" for c in src)
_pr=J("programs.json",{"programs":[]}).get("programs",[])
_ord={"open":0,"opening soon":1,"unknown":2,"closed":3}
progtab="| Status | Programme | Institution | City | Deadline | Typical window | Checked |\n|---|---|---|---|---|---|---|\n"+"".join(f"| **{x.get('status','unknown')}** | [{x['name']}]({x['url']}) | {x['institution']} | {x['city']} | {x.get('current_deadline') or ''} | {x.get('typical_window','')} | {x.get('last_checked') or 'never'} |\n" for x in sorted(_pr,key=lambda x:(_ord.get(x.get('status'),2),x.get('current_deadline') or '9999'))) if _pr else "_programs.json missing_\n"
figs=lambda a,b:f'<table><tr><td><img src="figures/{a}.svg" width="100%"></td><td><img src="figures/{b}.svg" width="100%"></td></tr></table>\n'
rd=f"""# phd-scout: nightly PhD digest for Kevin

**Website:** https://dudushi.github.io/phd-scout/ (RStudio-style workspace) and [the map with a deadline time slider](https://dudushi.github.io/phd-scout/map.html). Offline copy: [dashboard.html](dashboard.html).

**Last run {TS}: 2 new positions, 0 new labs, new channel: researchersjob.com. Archived 0, watch 0. Blocked: LinkedIn 429/999 on 6 of 44 list requests; Jobbnorge search 404, VUB / academicpositions not fetchable; EURAXESS, jobs.ac.uk, findaphd only via search**

## Closing soon (<=14 days)
"""+"".join(f"- **{s['deadline']}** ({days(s)} d): [{s['title']}]({s['url']}) ({s['institution']}), fit {s['fit']}, chances {s['chances']}\n" for s in closing)+f"""
## My applications
{apptab}
## Preferred: in or near a city hub, or industrial ({len(preferred)} of {len(open_pos)})
Hubs and distances: [hubs.json](hubs.json). This only orders and highlights; every fit is still listed below.

{ptable(preferred)}
## All open positions (every fit)
{ptable(open_pos)}
## Annual doctoral programmes (programs.json)
Graduate schools that hire through one call a year. Open calls are also in the tables above.

{progtab}
## Top 10 to email this month
{top10}

### Track A: on my path
{ltable(labsA)}
### Track B: new strong fit
{ltable(labsB)}
## Network insights
{ins}
![](figures/proposals_graph.svg)

Interactive graph: download graph/graph.html and open it in a browser.

## Plots
{figs('fit_distribution','deadlines')}{figs('by_country','growth')}<img src="figures/kevin_graph.svg" width="60%">

## Tonight's digest
{dig.split(chr(10),2)[2]}
## Archive
{archblk}
## Past digests
{past}

## Channels
{chtab}"""
open("README.md","w").write(rd)
# map.html needs coordinates (geo.json) and pictures (images.json): list what is missing so the scout fills it next run.
_geo=json.load(open("geo.json")) if os.path.exists("geo.json") else {"cities":{}}
_img=json.load(open("images.json")) if os.path.exists("images.json") else {"institutions":{},"people":{}}
_all=json.load(open("seen.json"))+json.load(open("labs.json"))
geo_missing=sorted({f"{x.get('city')}, {x.get('country')}" for x in _all if f"{x.get('city')}, {x.get('country')}" not in _geo.get("cities",{})})
img_missing=sorted({x.get("institution","") for x in _all if x.get("institution") and x["institution"] not in _img.get("institutions",{})})
pi_missing=sorted({n.strip() for l in json.load(open("labs.json")) if (l.get("fit") or 0)>=6 for n in (l.get("pi") or "").split("/") if n.strip() and not (_img.get("people",{}).get(n.strip()) or {}).get("photo")})
if geo_missing or img_missing: print("MAP: missing coordinates",geo_missing,"missing institution pictures",img_missing)
# site.json feeds index.html (GitHub Pages). Keep it: the website reads it every load.
W("site.json",dict(updated=TS,geo_missing=geo_missing,img_missing=img_missing,pi_photo_missing=pi_missing,status=re.sub(r"\*\*","",[x for x in rd.split("\n") if x.startswith("**Last run")][0]) if "**Last run" in rd else f"Last run {TS}",
  digests=sorted(os.listdir("digests"),key=lambda f:(f[:10],int((re.findall(r"run(\d+)",f) or ["1"])[0])),reverse=True),insights=ins))
# dashboard.html = index.html with every data file inlined: one file that works offline. The live site is GitHub Pages (index.html, map.html).
_emb={f:open(f,encoding="utf-8").read() for f in ["seen.json","labs.json","archive.json","applications.json","sources.json","site.json","images.json","hubs.json","prefs.json","graph/metrics.csv","graph/graph.html"]+[f"digests/{x}" for x in os.listdir("digests")] if os.path.exists(f)}
_js="<script>window.EMBED="+json.dumps(_emb,ensure_ascii=False).replace("</","<\\/")+";</script>"
open("dashboard.html","w",encoding="utf-8").write(open("index.html",encoding="utf-8").read().replace("<!--EMBED-->",_js,1))
print("built",len(open_pos),len(labs))
