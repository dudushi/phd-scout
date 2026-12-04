import json, datetime, os, csv, re, html
import numpy as np
import networkx as nx
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
R=os.path.dirname(os.path.abspath(__file__)); os.chdir(R)
TODAY=datetime.date(2026,12,4); TS=TODAY.isoformat()
def J(f,d=None):
    return json.load(open(f)) if os.path.exists(f) else d
def W(f,o): json.dump(o,open(f,"w"),indent=1,ensure_ascii=False)
D=lambda s: datetime.date.fromisoformat(s) if s else None

# ---------------- data (tonight's verified positions) ----------------
NEW=[
dict(id="kth-phd-probabilistic-ml-trapp",title="Doctoral student in Probabilistic Machine Learning (WASP; uncertainty, Bayesian methods and tractable models for sequential decision-making)",lab="Prof. M. Trapp (co-sup. D. Broman, H. Azizpour)",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/993487?l=en",deadline="2027-01-15",fit=8,chances="Medium",source="other (KTH vacancies)",topics=["bayesian ml","time series"],
 topic="WASP-funded PhD on uncertainty in modern ML models, its effect on sequential decision-making, and how Bayesian methods and tractable probabilistic models can robustify them. Salary per KTH doctoral agreement (amount not stated).",
 why=["Bayesian inference (MCMC), GLMs, bootstrap and Bayesian edge reinforcement at DaVynci match the uncertainty/Bayesian core; agentic LLM systems at DaVynci are explicitly listed as a merit.","Posting asks for 60 second-cycle credits in ICT-related subjects and strong math: Data Science and Engineering MSc should satisfy it.","WASP positions attract a large international pool; no published work on uncertainty quantification as such (L2R4D is probabilistic ranking, a bridge)."],emph="Probabilistic Learning-to-Rank in L2R4D as uncertainty-aware modelling; Bayesian edge reinforcement + agentic LLMs at DaVynci. Needs a 1-page human-written letter and CV."),
dict(id="kth-phd-ml-lindeberg-covariant-networks",title="Doctoral student in Machine Learning (covariant deep networks under geometric image transformations)",lab="Prof. T. Lindeberg, Computational Science and Technology",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/993494?l=en",deadline="2027-01-18",fit=6,chances="Medium",source="other (KTH vacancies)",topics=["computer vision"],
 topic="Scale-/transformation-covariant deep networks (Gaussian-derivative parameterisations), new benchmark datasets. Requires very good maths and PyTorch; computer vision strongly meritorious.",
 why=["PyTorch + dense prediction (U-Net, ResUNet) cover the engineering side; CV is strongly meritorious.","Theory/maths-heavy and far from EO ranking; no equivariance background.","Geometric DL is a Track B direction: multi-scale structure of satellite imagery could be the application."],emph="Dense-prediction experience on multi-resolution EO imagery; clean PyTorch code and benchmarks."),
dict(id="aarhus-phd-distributional-regression-env-risk",title="PhD in Advancing Environmental Risk Prediction through Distributional Regression (ML-enhanced, aquatic ecosystems)",lab="Assoc. Prof. P. Carvalho / Asst. Prof. J. Merder, Dept. of Environmental Science",institution="Aarhus University (Roskilde)",country="Denmark",city="Roskilde",url="https://phd.tech.au.dk/for-applicants/apply-here/saeropslag/advancing-environmental-risk-prediction-through-distributional-regression",deadline="2027-01-03",fit=6,chances="Medium",source="other (EGU jobs board, new channel)",topics=["bayesian ml","time series"],
 topic="Machine-learning-enhanced distributional regression to model the full response distribution (variability, extremes) of water quality, algal blooms and cyanotoxins under climate scenarios. Salary 'open' on EGU listing; start not stated.",
 why=["GLMs, Bayesian inference and bootstrap map onto distributional regression and extremes.","Environmental ecosystem application echoes the deforestation/climate work, though no imagery is involved.","Domain (aquatic ecology) is new; supervisors are environmental scientists, so ML depth may be modest. Official application page not opened (details via EGU listing)."],emph="Statistical modelling (GLM, bootstrap, MCMC) and environmental-data experience from IBAMA/INPE project."),
dict(id="ucd-phd-peatland-insar",title="PhD Scholarship: Modelling of peatland surface displacements from InSAR observations",lab="Dr. A. Hrysiewicz, School of Earth Sciences",institution="University College Dublin",country="Ireland",city="Dublin",url="https://www.egu.eu/jobs/8871/phd-scholarship-modelling-of-peatland-surface-displacements-from-insar-observations/",deadline=None,fit=5,chances="Medium",source="other (EGU jobs board, new channel)",topics=["remote sensing"],
 topic="Numerical modelling of bog surface motion from SAR/InSAR vs groundwater, peat properties and carbon emissions. Stipend EUR 25,000/yr tax free plus fees; Research Ireland funded; open until filled (apply by email with CV, cover letter, two referees).",
 why=["Remote sensing with strong Python and geospatial skills; EU-eligible profile fits.","Physics/numerical modelling rather than ML; InSAR experience missing.","Rolling deadline means no pressure, but a fast reply helps."],emph="Geospatial toolchain (GDAL/QGIS), SAR + optical fusion from ISPRS paper."),
dict(id="sap-cifre-phd-agentic-kg",title="PhD Student: Agentic AI, Knowledge Graphs, LLMs and Autonomous Query Reasoning (CIFRE, 3 years)",lab="SAP Labs France with academic partners (INRIA / CNRS / local universities)",institution="SAP Labs France",country="France",city="Mougins / Sophia-Antipolis",url="https://fr.linkedin.com/jobs/view/phd-student-agentic-ai-knowledge-graphs-llms-autonomous-query-reasoning-f-m-at-sap-4496636358",deadline=None,fit=7,chances="Medium",source="LinkedIn job",topics=["graph ml"],
 topic="Industrial doctorate: RDF knowledge graph from SAP Notes/docs, LLM agents translating natural-language to SPARQL. Posted ~2 days before search, 38 applicants at that time; deadline not stated.",
 why=["Knowledge graphs + agentic LLM systems at DaVynci is almost exactly the profile; Hugging Face, PyTorch listed.","RDF/SPARQL/graph databases are the main gap (Kevin works with GNNs on KGs, not SPARQL stacks).","Industrial PhD, so less academic freedom; French not required (a plus)."],emph="Production KG + agentic LLM system at DaVynci; GNN link prediction as a complement to SPARQL agents."),
]
for p in NEW: p.setdefault("institution",p["lab"])
CH={"Low":1,"Medium":2,"High":3}

LABS_NEW=[
dict(id="reimers-reichstein-jena",pi="Christian Reimers / Markus Reichstein",lab="Adapting Machine Learning for the Earth System (Dept. Biogeochemical Integration); ELLIS Unit Jena",institution="Max Planck Institute for Biogeochemistry, Jena",country="Germany",track="A",fit=7,why="ELLIS Unit Jena (MPI-BGC, Uni Jena, DLR) targets AI for climate and Earth system science. Reimers' group works on ML for the Earth system, e.g. 'Atmospheric transport modeling of CO2 with neural networks' (JAMES 2025), and hybrid hydrology-carbon models (GMD 2026). Spatio-temporal dense prediction and uncertainty overlap Kevin's EO and Bayesian skills.",recent_papers=["Atmospheric transport modeling of CO2 with neural networks, 2025 (Benson, Bastos, Reimers, Winkler, Yang, Reichstein; JAMES)","Hybrid hydrological-carbon cycle model H2CM, 2026 (GMD, preprint egusphere-2025-3123)"],page_url="https://www.bgc-jena.mpg.de/en/bgi/amles",openings_page="https://www.bgc-jena.mpg.de/en/bgi/amles",last_checked=TS,status="no opening verified tonight",topics=["remote sensing","time series","bayesian ml"],hook="Ranking/prioritisation losses and uncertainty for global carbon-flux upscaling from multimodal satellite stacks."),
dict(id="lindeberg-tony",pi="Tony Lindeberg",lab="Computational Science and Technology (CST), scale-space and covariant networks",institution="KTH Royal Institute of Technology",country="Sweden",track="B",fit=6,why="Recruiting for covariant deep networks (posting verified tonight). Geometric/equivariant deep learning is a CS direction new to Kevin where PyTorch dense prediction experience transfers; multi-scale structure of satellite imagery is a natural test bed.",recent_papers=["titles not verified tonight; see posting project 'Covariant deep networks under geometric image transformations'"],page_url="https://www.kth.se/lediga-jobb/993494?l=en",openings_page="https://www.kth.se/lediga-jobb/993494?l=en",last_checked=TS,status="recruiting (deadline 2027-01-18)",topics=["computer vision"],hook="Scale-covariant networks for EO imagery with variable ground sampling distance, using Kevin's L2R4D benchmark."),
dict(id="carvalho-pedro",pi="Pedro Carvalho / Julian Merder",lab="Dept. of Environmental Science (Roskilde)",institution="Aarhus University (Roskilde)",country="Denmark",track="B",fit=5,why="Recruiting for ML-enhanced distributional regression on aquatic ecosystems (posting verified via EGU tonight). Kevin's GLM/bootstrap/Bayesian skills transfer to biodiversity/ecology ML.",recent_papers=["titles not verified tonight"],page_url="https://phd.tech.au.dk/for-applicants/apply-here/saeropslag/advancing-environmental-risk-prediction-through-distributional-regression",openings_page="https://phd.tech.au.dk/for-applicants/apply-here/saeropslag/advancing-environmental-risk-prediction-through-distributional-regression",last_checked=TS,status="recruiting (deadline 2027-01-03)",topics=["bayesian ml","time series"],hook="Spatio-temporal distributional models of algal-bloom risk fused with Sentinel-2 imagery."),
dict(id="hrysiewicz-alexis",pi="Alexis Hrysiewicz",lab="Remote sensing and modelling team (peatlands, volcanoes, landslides)",institution="University College Dublin",country="Ireland",track="A",fit=4,why="SAR/InSAR remote sensing PI recruiting a PhD (verified tonight); modelling-heavy, light on ML.",recent_papers=["titles not verified tonight"],page_url="https://www.egu.eu/jobs/8871/phd-scholarship-modelling-of-peatland-surface-displacements-from-insar-observations/",openings_page="https://www.egu.eu/jobs/8871/phd-scholarship-modelling-of-peatland-surface-displacements-from-insar-observations/",last_checked=TS,status="recruiting (open until filled)",topics=["remote sensing"],hook="Learned InSAR time-series displacement forecasting with uncertainty."),
]

# ---------------- persist state ----------------
seen=J("seen.json",[]); sid={s["id"] for s in seen}
for p in NEW:
    if p["id"] not in sid:
        seen.append(dict(id=p["id"],title=p["title"],lab=p["lab"],url=p["url"],first_seen=TS,deadline=p["deadline"],fit=p["fit"],chances=p["chances"],country=p["country"],source=p["source"],institution=p["institution"],topics=p["topics"]))
W("seen.json",seen)
labs=J("labs.json",[]); lid={l["id"] for l in labs}
for l in LABS_NEW:
    if l["id"] not in lid: l["first_seen"]=TS; labs.append(l)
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

for l in labs:
    if l["id"]=="trapp-martin":
        l.update(status="recruiting: WASP PhD in Probabilistic ML, deadline 2027-01-15 (verified)",page_url="https://www.kth.se/lediga-jobb/993487?l=en",openings_page="https://www.kth.se/lediga-jobb/993487?l=en",last_checked=TS)
W("labs.json",labs)
if not any(c["id"]=="egu-jobs" for c in src):
    src.append(S("egu-jobs","EGU jobs board (NEW tonight)","https://www.egu.eu/jobs/","society job board",True,2))
for c in src:
    if c["id"] in("linkedin-guest-jobs","kth-vacancies","websearch"): c["last_used"]=TS
    if c["id"]=="kth-vacancies": c["hits_total"]+=2; c["hits_last_30d"]+=2
    if c["id"]=="linkedin-guest-jobs": c["hits_total"]+=1; c["hits_last_30d"]+=1
W("sources.json",src)
open_pos=[s for s in seen if not s["deadline"] or D(s["deadline"])>=TODAY]
open_pos.sort(key=lambda s:(-s["fit"],s["deadline"] or "9999"))
def dl(s): return s["deadline"] or "not stated"
def days(s): return (D(s["deadline"])-TODAY).days if s["deadline"] else None
closing=[s for s in open_pos if s["deadline"] and days(s)<=14]; closing.sort(key=lambda s:s["deadline"])
def link(s): return f"[link]({s['url']})"
def ptable(rows):
    o="| Fit | Chances | Title | Lab / PI | Country | Deadline | Source | Link |\n|---|---|---|---|---|---|---|---|\n"
    for s in rows: o+=f"| {s['fit']} | {s['chances']} | {s['title']} | {s['lab']} | {s['country']} | {dl(s)} | {s['source']} | {link(s)} |\n"
    return o
labsA=sorted([l for l in labs if l["track"]=="A"],key=lambda l:-l["fit"]); labsB=sorted([l for l in labs if l["track"]=="B"],key=lambda l:-l["fit"])
def ltable(rows):
    o="| Fit | PI | Lab | Institution | Country | Why | Recruiting? | Cold-email hook |\n|---|---|---|---|---|---|---|---|\n"
    for l in rows: o+=f"| {l['fit']} | [{l['pi']}]({l['page_url']}) | {l['lab']} | {l['institution']} | {l['country']} | {l['why']} | {l['status']} | {l['hook']} |\n"
    return o
top10="\n".join(f"{i+1}. **{l['pi']}** ({l['institution']}, fit {l['fit']}): {l['hook']}" for i,l in enumerate(sorted(labs,key=lambda l:-l["fit"])[:10]))
open("TRACKER.md","w").write(f"# Open positions (updated {TS})\n\n"+ptable(open_pos))
open("LABS.md","w").write(f"# Labs and professors (updated {TS})\n\n## Top 10 to email this month\n{top10}\n\n## Track A: on my path\n{ltable(labsA)}\n## Track B: new strong fit\n{ltable(labsB)}\n")

# ---------------- plots ----------------
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["CMU Serif","Computer Modern Roman","DejaVu Serif"],"font.size":8,"xtick.labelsize":7,"ytick.labelsize":7,"axes.linewidth":.6,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"figure.facecolor":"#0d1117","axes.facecolor":"#0d1117","savefig.facecolor":"#0d1117","savefig.edgecolor":"#0d1117","savefig.transparent":False,"text.color":"#e6edf3","axes.labelcolor":"#e6edf3","axes.titlecolor":"#e6edf3","axes.edgecolor":"#8b949e","xtick.color":"#8b949e","ytick.color":"#8b949e","xtick.labelcolor":"#e6edf3","ytick.labelcolor":"#e6edf3","grid.color":"#30363d","grid.alpha":.6,"legend.fontsize":7,"legend.frameon":True,"legend.facecolor":"#161b22","legend.edgecolor":"#30363d","legend.labelcolor":"#e6edf3"})
PAL=dict(A="#58a6ff",B="#d29922",pos="#ff7b72",gray="#8b949e")
import itertools
CC=dict(zip(sorted({s["country"] for s in seen}|{l["country"] for l in labs}),itertools.cycle(["#58a6ff","#d29922","#3fb950","#f778ba","#a371f7","#ff7b72","#79c0ff","#56d364"])))
def save(fig,n,note=None,ax=None):
    if note: fig.text(.99,.01,note,ha="right",fontsize=6,color="#8b949e",style="italic")
    fig.tight_layout(); fig.savefig(f"figures/{n}.svg"); fig.savefig(f"figures/{n}.png"); plt.close(fig)
few="few data so far" if len(seen)<10 else None
# 1 fit distribution
fig,ax=plt.subplots(figsize=(6.5,2.6)); bins=np.arange(0.5,10.6,1)
for lab,vals,c in [("positions",[s["fit"] for s in open_pos],PAL["pos"]),("labs Track A",[l["fit"] for l in labsA],PAL["A"]),("labs Track B",[l["fit"] for l in labsB],PAL["B"])]:
    if not vals: continue
    ax.hist(vals,bins=bins,alpha=.45,color=c,label=f"{lab} (n={len(vals)})")
    if len(set(vals))>1:
        xs=np.linspace(.5,10.5,200); bw=1.0; k=sum(np.exp(-.5*((xs-v)/bw)**2) for v in vals)/(len(vals)*bw*np.sqrt(2*np.pi)); ax.plot(xs,k*len(vals),color=c,lw=1)
ax.set_xlabel("fit score"); ax.set_ylabel("count"); ax.legend(); ax.set_xticks(range(1,11)); save(fig,"fit_distribution",few)
# 2 deadlines
fig,ax=plt.subplots(figsize=(6.5,3))
dp=[s for s in open_pos if s["deadline"]]
for s in dp: ax.scatter(D(s["deadline"]),s["fit"],s=30*CH[s["chances"]]**1.6,color=CC[s["country"]],alpha=.8,edgecolor="#0d1117",lw=.4)
ax.axvline(TODAY,color="#e6edf3",lw=.6,ls="--"); ax.text(TODAY,10.3,"today",fontsize=6,ha="center")
for i,s in enumerate(sorted(dp,key=lambda s:-s["fit"])[:5]): ax.annotate(s["institution"].split(",")[0][:22],(D(s["deadline"]),s["fit"]),xytext=(4,4+6*(i%2)),textcoords="offset points",fontsize=6)
for c,col in CC.items():
    if any(s["country"]==c for s in dp): ax.scatter([],[],color=col,label=c,s=18)
ax.set_ylim(0,10.8); ax.set_ylabel("fit"); ax.set_xlabel("deadline (marker size = chances L/M/H)"); ax.legend(ncol=3); fig.autofmt_xdate(); save(fig,"deadlines",few)
# 4 by country
cp=Counter(s["country"] for s in open_pos); cl=Counter(l["country"] for l in labs); cs=sorted(set(cp)|set(cl),key=lambda c:-(cp[c]+cl[c]))
fig,ax=plt.subplots(figsize=(6.5,2.4)); y=np.arange(len(cs)); ax.barh(y-.2,[cp[c] for c in cs],.4,color=PAL["pos"],label="open positions"); ax.barh(y+.2,[cl[c] for c in cs],.4,color=PAL["A"],label="labs")
ax.set_yticks(y); ax.set_yticklabels(cs); ax.invert_yaxis(); ax.legend(); save(fig,"by_country",few)
# 5 growth
dates=sorted({s["first_seen"] for s in seen}|{l.get("first_seen",TS) for l in labs}|{c["added"] for c in src})
def cum(items,key): return [sum(1 for i in items if key(i)<=d) for d in dates]
fig,ax=plt.subplots(figsize=(6.5,2.4)); xs=[D(d) for d in dates]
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
    for t in p["topics"]: G.add_edge("P:"+p["id"],"T:"+tmap.get(t,t),weight=1)
for l in labs:
    n="L:"+l["id"]; G.add_node(n,type="pi"+l["track"],label=l["pi"],url=l["page_url"],fit=l["fit"],title=f"{l['pi']} - {l['institution']} (fit {l['fit']}, {l['status']})")
    for t in l["topics"]: G.add_edge(n,"T:"+tmap[t],weight=1)
    i="I:"+l["institution"]; G.add_node(i,type="institution",label=l["institution"],url="",fit=0,title=l["institution"]); G.add_edge(n,i,weight=1)
for s in open_pos:
    n="O:"+s["id"]; G.add_node(n,type="position",label=s["institution"][:24],url=s["url"],fit=s["fit"],title=f"{s['title']} | fit {s['fit']} | chances {s['chances']} | deadline {dl(s)}")
    i="I:"+s["institution"]; G.add_node(i,type="institution",label=s["institution"],url="",fit=0,title=s["institution"]); G.add_edge(n,i,weight=1)
    for t in s["topics"]: G.add_edge(n,"T:"+tmap[t],weight=1)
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
vis=open("/tmp/s/vis.js").read()
gj=json.dumps(dict(nodes=nodes,edges=[dict(**{"from":e["from_"]},to=e["to"],width=e["value"]) for e in edges]))
open("graph/graph.html","w").write(f"""<!doctype html><html><head><meta charset="utf-8"><title>PhD scout graph {TS}</title><style>body{{margin:0;font-family:Georgia,serif;background:#0d1117;color:#e6edf3}}#g{{height:100vh}}#lg{{position:fixed;top:8px;left:8px;background:#161b22;color:#e6edf3;padding:6px 10px;font-size:12px;border:1px solid #30363d}}i{{display:inline-block;width:10px;height:10px;margin-right:4px}}</style></head><body><div id="lg"><b>PhD scout graph {TS}</b> (click node = open URL; border = community)<br>{''.join(f'<i style="background:{c}"></i>{n} ' for n,c in [("Kevin",COL["kevin"]),("topic",COL["topic"]),("paper",COL["paper"]),("institution",COL["institution"]),("position",COL["position"]),("PI Track A",COL["piA"]),("PI Track B",COL["piB"])])}<br>size = personalised PageRank from Kevin</div><div id="g"></div><script>{vis}</script><script>var d={gj};var net=new vis.Network(document.getElementById('g'),{{nodes:new vis.DataSet(d.nodes),edges:new vis.DataSet(d.edges)}},{{physics:{{stabilization:{{iterations:250}},barnesHut:{{gravitationalConstant:-6000,springLength:110}}}},nodes:{{font:{{color:'#e6edf3',size:11}}}},edges:{{color:{{color:'#8b949e'}},smooth:false}},interaction:{{hover:true}}}});net.on('click',function(p){{if(p.nodes.length){{var n=d.nodes.find(x=>x.id==p.nodes[0]);if(n&&n.url)window.open(n.url,'_blank')}}}});</script></body></html>""")
# static graphs
def draw(G,pos,fname,labels_top,figsize,title=None):
    fig,ax=plt.subplots(figsize=figsize); ax.axis("off")
    nx.draw_networkx_edges(G,pos,ax=ax,alpha=.35,width=.5,edge_color="#8b949e")
    for t in COL:
        ns=[n for n in G if G.nodes[n]["type"]==t]
        if ns: nx.draw_networkx_nodes(G,pos,nodelist=ns,ax=ax,node_color=COL[t],node_size=[30+max(G.nodes[n]["fit"],1)*22 if t!="kevin" else 500 for n in ns],edgecolors=[CPAL[cid[n]%7] if n in cid else "#e6edf3" for n in ns],linewidths=1,node_shape="*" if t=="kevin" else ("s" if t=="position" else "o"))
    nx.draw_networkx_labels(G,pos,{n:G.nodes[n]["label"][:26] for n in labels_top},font_size=5,font_family="serif",font_color="#e6edf3",ax=ax)
    for t,l in [("piA","PI Track A"),("piB","PI Track B"),("position","open position"),("topic","topic"),("paper","paper")]: ax.scatter([],[],color=COL[t],label=l,s=14)
    ax.legend(loc="lower left",ncol=2); fig.tight_layout(); fig.savefig(f"figures/{fname}.svg"); fig.savefig(f"figures/{fname}.png"); plt.close(fig)
pos=nx.kamada_kawai_layout(G)
topn=[n for n,_ in sorted(pr.items(),key=lambda x:-x[1]) if G.nodes[n]["type"]!="institution"][:15]
draw(G,pos,"proposals_graph",topn,(6.5,5.5))
H=G.subgraph([n for n in G if G.nodes[n]["type"]!="institution"]).copy()
for n in H: pass
pos2=nx.spring_layout(H,seed=1,k=.6,weight="weight")
draw(H,pos2,"kevin_graph",[n for n in H if H.nodes[n]["type"] in("kevin","topic","piA","piB")],(6.5,5))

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
newlabsA=[l for l in LABS_NEW if l["track"]=="A"]; newlabsB=[l for l in LABS_NEW if l["track"]=="B"]
def pos_md(s,p):
    return f"### {p['title']}\n- **Lab / PI:** {p['lab']}; {p['institution']}, {p['city']}, {p['country']}\n- **Link:** {p['url']} | **Deadline:** {dl(s)} | **Source:** {p['source']}\n- **Topic:** {p['topic']}\n- **Fit {p['fit']}/10, chances {p['chances']}:**\n"+"".join(f"  - {w}\n" for w in p["why"])+f"- **Emphasise:** {p['emph']}\n\n"
byid={p["id"]:p for p in NEW}
dig=f"# PhD digest {TS} (second run of the day)\n\n**{len(NEW)} new verified positions, {len(LABS_NEW)} new labs. New channel: EGU jobs board. Unreachable/blocked tonight: LinkedIn guest HTTP 429 on ~12 of 40 queries (some queries lost), LinkedIn jobPosting for KTH card (429), EURAXESS, Jobbnorge, academicpositions.com, findaphd.com, arXiv API (carried over from the earlier run).**\n\n## Known lab now hiring\n- **Martin Trapp (KTH)** now has a verified WASP PhD in Probabilistic ML, deadline 2027-01-15 (was an unverified lead this morning).\n\n## Closing soon (<=14 days)\n"+"".join(f"- **{s['deadline']}** ({days(s)} d): {s['title']} ({s['institution']}) fit {s['fit']}, {s['url']}\n" for s in closing)+"\n## New positions (by fit)\n"+"".join(pos_md(s,byid[s["id"]]) for s in open_pos if s["id"] in byid)
dig+="## New labs on your path (Track A)\n"+"".join(f"- **{l['pi']}** ({l['institution']}, fit {l['fit']}): {l['why']} Hook: {l['hook']}\n" for l in newlabsA)+"\n## New directions to consider (Track B)\n"+"".join(f"- **{l['pi']}** ({l['institution']}, fit {l['fit']}): {l['why']} Transferable skill: {'PyTorch dense prediction' if 'lindeberg' in l['id'] else 'GLM / Bayesian / bootstrap statistics'}. Hook: {l['hook']}\n" for l in newlabsB)
dig+="""
## New channel tonight
EGU jobs board (egu.eu/jobs): reachable, newest-first listing with posting dates and Earth/climate focus; 2 useful PhD hits tonight (Aarhus, UCD). Also seen via search: ml-news / uai-list Google Groups archives (indexed PhD calls; not yet a tracked channel).

## Unverified leads (not in the table)
- KTH "Doktorand inom maskininlärning" LinkedIn card (job 4497855574): LinkedIn blocked the detail page; probably one of the KTH ML posts already tracked.
- Univ. of Mannheim PhD in relational foundation models (ml-news, April 2026), UvA/other graph-learning calls: posted in 2026 but no deadline checked; likely closed.
- LinkedIn cards seen, not tracked (low fit or no verified detail): UvA computational PhD in breast-cancer biomarkers, TU/e Efficient Online Optimization, NTNU ML-enhanced FSI modelling, KIT Intelligent and Responsible Information Systems, DFKI Kaiserslautern PhD candidates, Tampere MSCA INSIGHT doctoral network.
- Closed/not open: Polito DBDMG safe-by-design DL PhD (closed 14 Nov 2025), ELLIS PhD Program 2026 call (closed 31 Oct 2026), Wageningen EO causal ML (closed May 2026), TUM SIPEO jobs page lists no posts.

## Searches done
LinkedIn guest search: 40 keyword/location requests (28 returned results, 12 got HTTP 429); 6 WebSearch queries (EO PhD, graph GNN PhD, KTH ML, Earth-system ML, relational DL, EO foundation models); fetches: EGU jobs, TUM SIPEO, KTH vacancies list and 2 KTH postings, Aarhus/UCD listings via EGU, SAP LinkedIn posting, Polito DBDMG. Fewer than 25 fetches/searches in total tonight because this is the second run of the day (earlier run covered KTH/ELLIS/AcademicTransfer/MCML/EURAXESS).
"""
open(f"digests/{TS}-run2.md","w").write(dig)
past="\n".join(f"- [{f[:-3]}](digests/{f})" for f in sorted(os.listdir("digests"),reverse=True))
chtab="| Channel | Kind | Reachable | Hits (30d) |\n|---|---|---|---|\n"+"".join(f"| {c['name']} | {c['kind']} | {'yes' if c['reachable'] else 'no'} | {c['hits_last_30d']} |\n" for c in src)
figs=lambda a,b:f'<table><tr><td><img src="figures/{a}.svg" width="100%"></td><td><img src="figures/{b}.svg" width="100%"></td></tr></table>\n'
rd=f"""# phd-scout: nightly PhD digest for Kevin

**Last run {TS}: {len(NEW)} new positions, {len(LABS_NEW)} new labs, new channel: EGU jobs board. Unreachable: EURAXESS, Jobbnorge, academicpositions.com, findaphd.com, arXiv API; LinkedIn guest partly rate-limited (429).**

## Closing soon (<=14 days)
"""+"".join(f"- **{s['deadline']}** ({days(s)} d): [{s['title']}]({s['url']}) ({s['institution']}), fit {s['fit']}, chances {s['chances']}\n" for s in closing)+f"""
## Open positions
{ptable(open_pos)}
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
## Past digests
{past}

## Channels
{chtab}"""
open("README.md","w").write(rd)
print("built",len(open_pos),len(labs))
