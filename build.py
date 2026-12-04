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
dict(id="mcml-phd-matchmaking-2027",title="MCML PhD Matchmaking Call 2027 (fully funded PhDs, Foundations of ML / Vision / Domain-specific ML)",lab="Munich Center for Machine Learning (TUM + LMU)",country="Germany",city="Munich",url="https://mcml.ai/opportunities/",deadline="2026-12-07",fit=8,chances="Low",source="other (mcml.ai)",topics=["computer vision","remote sensing","bayesian ml","graph ml"],
 topic="Annual call matching top MS graduates to MCML PI groups (incl. Zhu's EO group at TUM, Cremers' vision group). Portal closes 7 Dec 2026 09:00 CET.",
 why=["Groups in area B (vision) and C (domain-specific ML) fit L2R4D / multimodal fusion for EO; 2 first-author papers (JSTARS, ISPRS) are a real asset.","Very competitive central call, no specific project: low odds despite strong fit.","Only 3 days left: needs CV, transcripts, statement and likely referees right now."],emph="First-author JSTARS paper; name 2-3 target PIs (e.g. Zhu/TUM) and a concrete EO + ranking proposal."),
dict(id="uva-evelyn-2-phds-ai-for-science",title="Two PhD positions in AI for Science (EVELYN, Horizon Europe): pos. 1 multimodal foundation models for scientific tasks",lab="Prof. E. Kanoulas / Dr. A. Lucic, IRLab, Informatics Institute",institution="University of Amsterdam",country="Netherlands",city="Amsterdam",url="https://www.academictransfer.com/en/jobs/365229/two-phd-positions-in-ai-for-science-at-the-university-of-amsterdam/",deadline="2027-01-15",fit=9,chances="Medium",source="other (AcademicTransfer)",topics=["remote sensing","computer vision","learning-to-rank"],
 topic="4-year PhD adapting multimodal foundation models to environmental science: satellite detection maps (oil spills, plastic), simulation surrogates, retrieval and ranked evidence. Salary indication EUR 3,204-4,051/month. Position 2 is mechanistic interpretability (weaker fit).",
 why=["Satellite-imagery segmentation + retrieval/ranking from an IR lab maps directly onto L2R4D (learning-to-rank on dense EO) and the ISPRS fusion paper.","Environmental monitoring is the exact domain of the Amazon deforestation work with IBAMA/INPE.","Gap: no published work on foundation-model fine-tuning/PEFT; Dutch PhD market is competitive (dozens of applicants)."],emph="L2R4D as ranking-meets-EO evidence; propose PEFT of an EO foundation model with ranking loss."),
dict(id="uva-phd-bayesian-statistics-deep-learning",title="PhD in Bayesian Statistics and Deep Learning (Bayesian structure learning + tabular foundation models, cardiac surgery outcomes)",lab="Statistics / ML, with Amsterdam UMC",institution="University of Amsterdam",country="Netherlands",city="Amsterdam",url="https://www.academictransfer.com/en/jobs/366090/phd-in-bayesian-statistics-and-deep-learning/",deadline="2027-01-15",fit=7,chances="Medium",source="LinkedIn job + AcademicTransfer",topics=["bayesian ml","graph ml"],
 topic="Bayesian structure learning of dependency graphs guiding tabular foundation models; calibration and uncertainty; 78k-patient heart registry. Salary indication EUR 3,204-4,051/month.",
 why=["MCMC/Bayesian inference, bootstrap, GLMs and graph learning (R-GCN, Bayesian edge reinforcement at DaVynci) match the methods.","Medical tabular domain is new to Kevin and not remote sensing; no tabular-FM experience.","Statistics-heavy profile may favour applicants with a stats MSc."],emph="Bayesian edge reinforcement on a knowledge graph at DaVynci; MCMC and calibration."),
dict(id="kth-phd-probabilistic-ml-fluid-mechanics",title="Doctoral student in probabilistic machine learning for fluid mechanics",lab="Prof. S. Bagheri, FLOW, Fluids and Surfaces Group",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/982870?l=en",deadline="2026-12-21",fit=6,chances="Medium",source="other (KTH vacancies, new channel)",topics=["bayesian ml","time series"],
 topic="Trustworthy probabilistic inference, optimization and data assimilation for charged turbulent flows (sparse costly measurements, calibration, experimental design).",
 why=["Bayesian inference + uncertainty + dense spatio-temporal prediction transfers; ML-first framing.","Fluid mechanics domain gap; physics-informed background not in profile.","Swedish PhD = employed, salaried; international applicant pool moderate."],emph="Bayesian/MCMC skills and dense spatio-temporal prediction under sparse supervision."),
dict(id="kth-phd-scalable-ml",title="Doctoral student in scalable machine learning ('Turning the Air into an AI Computer', KAW)",lab="Prof. M. Johansson, EECS",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/992485?l=en",deadline="2027-01-15",fit=5,chances="Medium",source="LinkedIn job + KTH vacancies",topics=["time series"],
 topic="Fast, resource-efficient ML at the intersection of ML, optimisation, information theory and communications.",
 why=["Optimisation background (MILP thesis) and HPC experience help.","Theory/communications-heavy, far from EO/graph work.","Low overlap with publications."],emph="Optimisation + HPC experience; ability to develop own research questions."),
dict(id="kth-licentiate-ai-multisensor-railway",title="Doctoral student (licentiate) in AI and Multi-Sensor Railway Monitoring",lab="Assoc. Prof. A. Nascetti, Geodesy and Geoinformatics",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/992477?l=en",deadline="2026-12-24",fit=6,chances="Medium",source="other (KTH vacancies, new channel)",topics=["computer vision","remote sensing"],
 topic="AI extraction of geometric/semantic information (side ditches) from LiDAR and low-cost AI cameras on the Swedish railway; validated with Trafikverket.",
 why=["Segmentation of geospatial data, GDAL/geo skills and multimodal fusion fit; Nascetti works in EO ML.","Licentiate = 2-year half-PhD (may continue to PhD, check with PI); infrastructure not environment.","Point-cloud/LiDAR experience missing."],emph="ISPRS multimodal fusion paper; geospatial toolchain (GDAL/QGIS)."),
dict(id="kth-licentiate-ai-spatial-planning",title="Doctoral student (licentiate) in AI-Driven Sustainable Spatial Planning",lab="Assoc. Prof. Z. Kalantari, Environmental Engineering",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/991843?l=en",deadline="2026-12-24",fit=5,chances="Medium",source="other (KTH vacancies, new channel)",topics=["remote sensing"],
 topic="AI-based decision-support for land use and nature-based solutions in climate-neutral cities (Formas; MIT, UIUC partners).",
 why=["Geospatial modelling + ML overlap; urban bus optimisation B.Sc. thesis is a loose link.","Applied planning focus, less ML novelty; licentiate (2 years)."],emph="Geospatial ML and optimisation background."),
dict(id="kth-licentiate-compound-climate-risks",title="Doctoral student (licentiate) in compound climate risks and adaptation (CASCADES)",lab="Assoc. Prof. Z. Kalantari / G. Taheri, SEED",institution="KTH Royal Institute of Technology",country="Sweden",city="Stockholm",url="https://www.kth.se/lediga-jobb/991900?l=en",deadline="2026-12-24",fit=4,chances="Medium",source="other (KTH vacancies, new channel)",topics=["remote sensing","time series"],
 topic="AI on large floods/heatwaves/droughts and air-pollution datasets to estimate compound-exposure health burdens.",
 why=["Climate data + ML, but health/epidemiology focus.","Licentiate; modest ML depth."],emph="Climate/EO data experience; statistics (GLM, bootstrap)."),
dict(id="ellis-tampere-multimodal-phd",title="PhD in Multimodal Learning, Foundation Models and Agentic Systems",lab="Multimodal Intelligence Lab, ELLIS Institute Finland",institution="Tampere University / ELLIS Institute Finland",country="Finland",city="Tampere / Helsinki",url="https://ellis.eu/research/jobs/2026-12-31-multiple-phd-and-postdoc-positions-in-multimodal-learning-found",deadline="2026-12-31",fit=6,chances="Medium",source="other (ELLIS jobs)",topics=["computer vision"],
 topic="Multimodal/generative learning, reliable foundation models, adaptation and continual learning; application details on the group page.",
 why=["Multimodal fusion paper + agentic LLM work at DaVynci fit.","Robotics/driving/healthcare orientation, not EO; ELLIS-branded, so competitive.","Official group page linked from ELLIS was not opened; check requirements there."],emph="Multimodal fusion first-author paper and agentic systems."),
dict(id="supsi-idsia-phd-causal-multi-agent",title="PhD Student in AI: Causal Modelling and Multi-Agent Systems (SNSF Formal Epistemology of Human-AI Interactions)",lab="IDSIA USI-SUPSI",institution="SUPSI",country="Switzerland",city="Lugano",url="https://ch.linkedin.com/jobs/view/phd-student-in-artificial-intelligence-causal-modelling-and-multi-agent-systems-at-university-of-applied-sciences-and-arts-of-southern-switzerland-4496314763",deadline=None,fit=4,chances="Low",source="LinkedIn job",topics=["bayesian ml"],
 topic="Formal methods to represent and optimise human-AI interaction protocols; start 1 Feb 2027.",
 why=["Italian-speaking location is a plus; formal/epistemic focus far from Kevin's applied work.","Deadline not stated in the LinkedIn text."],emph="Optimisation and Bayesian background."),
dict(id="dfki-nexbite-3-phds-heilbronn",title="3 PhD candidates: AI for next-generation food technology (explainable GNNs on a microbiome-gut-brain knowledge graph, agentic recommenders)",lab="NexBite@DFKI (Prof. A. Dengel's research area)",institution="DFKI",country="Germany",city="Heilbronn",url="https://de.linkedin.com/jobs/view/doktorand-innen-phd-candidates-m-w-d-x-at-deutsches-forschungszentrum-f%C3%BCr-k%C3%BCnstliche-intelligenz-dfki-4495305697",deadline=None,fit=6,chances="Medium",source="LinkedIn job",topics=["graph ml"],
 topic="Topics: explainable GNNs on a knowledge graph, generative peptide design, others; immediate start, 24-month initial contract. Applicants choose a topic.",
 why=["R-GCN/NBFNet on knowledge graphs at DaVynci is a direct match for the GNN topic.","Domain (food/biology) is new; 24-month initial contract; 96 applicants after 6 days.","Deadline not stated; apply early."],emph="Production GNN/KG experience and Bayesian edge reinforcement."),
dict(id="polimi-phd-online-learning-game-theory",title="PhD in Online Learning and Computational Game Theory (FIS3 Starting Grant)",lab="Prof. A. Marchesi",institution="Politecnico di Milano",country="Italy",city="Milan",url="https://ellis.eu/research/jobs/2026-12-31-phd-in-online-learning-and-computational-game-theory",deadline="2026-12-31",fit=3,chances="Medium",source="other (ELLIS jobs)",topics=["bayesian ml"],
 topic="Theory-leaning 3-year PhD operationalising game-theoretic models in ML systems; contact PI with CV.",
 why=["Italian base and Polimi/Politecnico di Torino ties; MILP background helps.","Theoretical, little overlap with EO/GNN work."],emph="Optimisation/MILP and mathematical background."),
]
for p in NEW: p.setdefault("institution",p["lab"])
CH={"Low":1,"Medium":2,"High":3}

LABS_NEW=[
dict(id="zhu-xiaoxiang",pi="Xiaoxiang Zhu",lab="Chair of Data Science in Earth Observation (SiPEO)",institution="TU Munich",country="Germany",track="A",fit=9,why="Leads EO ML (projects ThinkingEarth, AUROrA, EarthCare, ML4Earth listed on lab page, opened tonight). Direct home for L2R4D-style dense EO prediction and multimodal fusion; MCML member (MCML call closes 7 Dec).",recent_papers=["titles not verified tonight (arXiv API unreachable); check lab publications page"],page_url="https://www.asg.ed.tum.de/sipeo/jobs",openings_page="https://www.asg.ed.tum.de/sipeo/jobs",last_checked=TS,status="no opening visible on page tonight; apply via MCML",topics=["remote sensing","computer vision","time series"],hook="Ranking-based prioritisation (L2R4D) as a loss for foundation-model fine-tuning on multimodal Sentinel stacks."),
dict(id="kanoulas-evangelos",pi="Evangelos Kanoulas",lab="Information Retrieval Lab (IRLab)",institution="University of Amsterdam",country="Netherlands",track="A",fit=8,why="Runs the EVELYN foundation-models-for-environment project (posting verified tonight); IR lab = ranking expertise that matches Kevin's learning-to-rank. Co-supervises with Dr. A. Lucic.",recent_papers=["titles not verified tonight"],page_url="https://www.academictransfer.com/en/jobs/365229/two-phd-positions-in-ai-for-science-at-the-university-of-amsterdam/",openings_page="https://www.academictransfer.com/en/jobs/365229/two-phd-positions-in-ai-for-science-at-the-university-of-amsterdam/",last_checked=TS,status="recruiting (deadline 2027-01-15)",topics=["learning-to-rank","remote sensing","computer vision"],hook="Probabilistic L2R for retrieving and ranking satellite evidence for environmental detections."),
dict(id="trapp-martin",pi="Martin Trapp",lab="Probabilistic ML group (WASP)",institution="KTH Royal Institute of Technology",country="Sweden",track="A",fit=8,why="Works on reliability and uncertainty of ML models with tractable probabilistic models; fits Kevin's Bayesian/MCMC skills. His WASP PhD call closed 19 Dec 2025 (per search result); a LinkedIn card says KTH posted a probabilistic-ML doctoral post 1 day ago (deadline not in text, KTH listing not found).",recent_papers=["titles not verified tonight"],page_url="https://www.kth.se/lediga-jobb?l=en",openings_page="https://www.kth.se/lediga-jobb?l=en",last_checked=TS,status="possible new WASP call (unverified)",topics=["bayesian ml"],hook="Calibrated uncertainty for ranking losses on dense spatial predictions (L2R4D with probabilistic circuits)."),
dict(id="nascetti-andrea",pi="Andrea Nascetti",lab="Geoinformatics / Geodesy",institution="KTH Royal Institute of Technology",country="Sweden",track="A",fit=7,why="Supervises the railway-monitoring licentiate (verified tonight); works on EO foundation-model themes at KTH per search hits (not verified).",recent_papers=["titles not verified tonight"],page_url="https://www.kth.se/lediga-jobb/992477?l=en",openings_page="https://www.kth.se/lediga-jobb/992477?l=en",last_checked=TS,status="recruiting (licentiate, 2026-12-24)",topics=["remote sensing","computer vision"],hook="Multimodal SAR/optical fusion pipeline transferred to LiDAR+camera, ask about PhD continuation."),
dict(id="bagheri-shervin",pi="Shervin Bagheri",lab="FLOW, Fluids and Surfaces Group",institution="KTH Royal Institute of Technology",country="Sweden",track="B",fit=6,why="Probabilistic ML for inference and data assimilation in turbulent flows (posting verified tonight). Transfer: Bayesian inference and dense spatio-temporal prediction are an edge over typical fluid-mechanics applicants; ML surrogates for simulation is a new CS direction for Kevin.",recent_papers=["titles not verified tonight"],page_url="https://www.kth.se/lediga-jobb/982870?l=en",openings_page="https://www.kth.se/lediga-jobb/982870?l=en",last_checked=TS,status="recruiting (2026-12-21)",topics=["bayesian ml","time series"],hook="Ranking-based experimental design (which sensors to place) for sparse flow measurements."),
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
plt.rcParams.update({"font.family":"serif","mathtext.fontset":"cm","font.serif":["CMU Serif","Computer Modern Roman","DejaVu Serif"],"font.size":8,"xtick.labelsize":7,"ytick.labelsize":7,"axes.linewidth":.6,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":200,"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white","legend.fontsize":7,"legend.frameon":False})
PAL=dict(A="#4C78A8",B="#E39A3B",pos="#C0504D",gray="#8A8F98")
CC=dict(zip(sorted({s["country"] for s in seen}|{l["country"] for l in labs}),["#4C78A8","#E39A3B","#59A14F","#B07AA1","#76B7B2","#C0504D","#9C755F","#BAB0AC"]))
def save(fig,n,note=None,ax=None):
    if note: fig.text(.99,.01,note,ha="right",fontsize=6,color="gray",style="italic")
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
for s in dp: ax.scatter(D(s["deadline"]),s["fit"],s=30*CH[s["chances"]]**1.6,color=CC[s["country"]],alpha=.8,edgecolor="k",lw=.4)
ax.axvline(TODAY,color="k",lw=.6,ls="--"); ax.text(TODAY,10.3,"today",fontsize=6,ha="center")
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
COL=dict(kevin="#222222",topic="#8A8F98",paper="#59A14F",institution="#D9D9D9",position="#C0504D",piA="#4C78A8",piB="#E39A3B")
CPAL=["#4C78A8","#E39A3B","#59A14F","#B07AA1","#76B7B2","#9C755F","#C0504D"]
nodes=[]; edges=[]
for n,d in G.nodes(data=True):
    nodes.append(dict(id=n,label=d["label"],color=dict(background=COL[d["type"]],border=CPAL[cid[n]%7]),borderWidth=3,size=8+260*pr[n]**.8 if d["type"]!="kevin" else 30,title=f"{d['title']}\ntype: {d['type']}  community: {cid[n]}\nPPR {pr[n]:.4f}  betweenness {bt[n]:.3f}  degree {G.degree(n)}",url=d["url"],shape="star" if d["type"]=="kevin" else ("box" if d["type"]=="position" else "dot"),font=dict(face="serif",size=11)))
for a,b,d in G.edges(data=True): edges.append(dict(from_=a,to=b,value=d["weight"]))
W("graph/graph.json",dict(nodes=nodes,edges=[{"from":e["from_"],"to":e["to"],"weight":e["value"]} for e in edges]))
vis=open("/tmp/s/vis.js").read()
gj=json.dumps(dict(nodes=nodes,edges=[dict(**{"from":e["from_"]},to=e["to"],width=e["value"]) for e in edges]))
open("graph/graph.html","w").write(f"""<!doctype html><html><head><meta charset="utf-8"><title>PhD scout graph {TS}</title><style>body{{margin:0;font-family:Georgia,serif}}#g{{height:100vh}}#lg{{position:fixed;top:8px;left:8px;background:#fffd;padding:6px 10px;font-size:12px;border:1px solid #ccc}}i{{display:inline-block;width:10px;height:10px;margin-right:4px}}</style></head><body><div id="lg"><b>PhD scout graph {TS}</b> (click node = open URL; border = community)<br>{''.join(f'<i style="background:{c}"></i>{n} ' for n,c in [("Kevin","#222"),("topic",COL["topic"]),("paper",COL["paper"]),("institution",COL["institution"]),("position",COL["position"]),("PI Track A",COL["piA"]),("PI Track B",COL["piB"])])}<br>size = personalised PageRank from Kevin</div><div id="g"></div><script>{vis}</script><script>var d={gj};var net=new vis.Network(document.getElementById('g'),{{nodes:new vis.DataSet(d.nodes),edges:new vis.DataSet(d.edges)}},{{physics:{{stabilization:{{iterations:250}},barnesHut:{{gravitationalConstant:-6000,springLength:110}}}},edges:{{color:{{color:'#aaa'}},smooth:false}},interaction:{{hover:true}}}});net.on('click',function(p){{if(p.nodes.length){{var n=d.nodes.find(x=>x.id==p.nodes[0]);if(n&&n.url)window.open(n.url,'_blank')}}}});</script></body></html>""")
# static graphs
def draw(G,pos,fname,labels_top,figsize,title=None):
    fig,ax=plt.subplots(figsize=figsize); ax.axis("off")
    nx.draw_networkx_edges(G,pos,ax=ax,alpha=.25,width=.5,edge_color="#888")
    for t in COL:
        ns=[n for n in G if G.nodes[n]["type"]==t]
        if ns: nx.draw_networkx_nodes(G,pos,nodelist=ns,ax=ax,node_color=COL[t],node_size=[30+max(G.nodes[n]["fit"],1)*22 if t!="kevin" else 500 for n in ns],edgecolors=[CPAL[cid[n]%7] if n in cid else "k" for n in ns],linewidths=1,node_shape="*" if t=="kevin" else ("s" if t=="position" else "o"))
    nx.draw_networkx_labels(G,pos,{n:G.nodes[n]["label"][:26] for n in labels_top},font_size=5,font_family="serif",ax=ax)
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
dig=f"# PhD digest {TS}\n\n**{len(NEW)} new verified positions, {len(LABS_NEW)} new labs. New channel: KTH vacancies portal. Blocked/unreachable: EURAXESS (server error), Jobbnorge, academicpositions.com (403), findaphd.com (403), arXiv API, wur.nl (404 page). LinkedIn guest search worked tonight (some Switzerland/Germany queries returned 0 cards, probably rate limiting).**\n\n## Closing soon (<=14 days)\n"+"".join(f"- **{s['deadline']}** ({days(s)} d): {s['title']} ({s['institution']}) fit {s['fit']}, {s['url']}\n" for s in closing)+"\n## New positions (by fit)\n"+"".join(pos_md(s,byid[s["id"]]) for s in open_pos if s["id"] in byid)
dig+="## New labs on your path (Track A)\n"+"".join(f"- **{l['pi']}** ({l['institution']}, fit {l['fit']}): {l['why']} Hook: {l['hook']}\n" for l in newlabsA)+"\n## New directions to consider (Track B)\n"+"".join(f"- **{l['pi']}** ({l['institution']}, fit {l['fit']}): {l['why']} Hook: {l['hook']}\n" for l in newlabsB)
dig+="""
## New channel tonight
KTH vacancies portal (kth.se/lediga-jobb): reachable, shows deadline per post, 5 useful doctoral posts. Also first use of the ELLIS jobs board, AcademicTransfer and the MCML call page (all reachable, recorded in sources.json).

## Unverified leads (not in the table)
- KTH: LinkedIn card "Doktorand inom probabilistisk maskininlärning" (Trapp, WASP) posted 1 day ago; official KTH listing and deadline not found. Last year's identical call closed 19 Dec 2025, so expect a similar mid/late-December deadline.
- Forschungszentrum Julich "Scalable AI and Advanced Computing for EO" and a Helmholtz "AI+HPC for EO foundation models" PhD: seen only in search snippets, deadline unknown.
- TUM SIPEO jobs page lists no open post tonight; EPFL EO foundation-model PhD (Sion) is filled; TU Berlin BIFOLD EO FM post removed; Aalborg graph representation learning PhD closed (2 Aug 2026); UZH canopy height closed.
- Other ELLIS-listed PhDs seen but low fit, not tracked: PoliMi Responsible AI/Computational Social Science (31 Dec 2026), Milano-Bicocca Cognitive AI (17 Dec 2026).

## Searches done
LinkedIn guest search: 10 keywords x 4 locations (40 requests, 1 page each; no pages 2-3 to stay within budget); 5 WebSearch queries; KTH, ELLIS, AcademicTransfer, MCML, jobs.ac.uk, EURAXESS, Jobbnorge, EPFL, TUM, WUR, TU Berlin, EGU fetches. LinkedIn PI-post and company-page discovery was not done tonight (the 3 non-LinkedIn leads above took priority).
"""
open(f"digests/{TS}.md","w").write(dig)
past="\n".join(f"- [{f[:-3]}](digests/{f})" for f in sorted(os.listdir("digests"),reverse=True))
chtab="| Channel | Kind | Reachable | Hits (30d) |\n|---|---|---|---|\n"+"".join(f"| {c['name']} | {c['kind']} | {'yes' if c['reachable'] else 'no'} | {c['hits_last_30d']} |\n" for c in src)
figs=lambda a,b:f'<table><tr><td><img src="figures/{a}.svg" width="100%"></td><td><img src="figures/{b}.svg" width="100%"></td></tr></table>\n'
rd=f"""# phd-scout: nightly PhD digest for Kevin

**Last run {TS}: {len(NEW)} new positions, {len(LABS_NEW)} new labs, new channel: KTH vacancies portal. Unreachable: EURAXESS, Jobbnorge, academicpositions.com, findaphd.com, arXiv API.**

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
