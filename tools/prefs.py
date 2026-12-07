"""Kevin's place / type preference for each position and lab -> prefs.json.
where: "in" (<= in_km from a hub), "near" (<= near_km), "far", or "?" (city not in geo.json).
industrial: the item's own "industrial" field if set, else a keyword guess (CIFRE, industrial PhD, company labs).
pref: True if in/near a hub or industrial. Preference only: never changes fit, never hides anything.
Run alone (python3 tools/prefs.py) or import compute() from build.py."""
import json, math, os, re
IND=re.compile(r"\bCIFRE\b|industrial (phd|doctor)|industry[- ]funded|company[- ]funded|\bEID\b|\bSAP\b|\bBosch\b|\bSiemens\b|\bPhilips\b|\bEricsson\b|\bNokia\b|\bASML\b|\bAirbus\b|\bThales\b|\bHuawei\b|\bNVIDIA\b|\bGoogle\b|\bMicrosoft\b|\bAmazon\b|\bIBM\b|\bNovo Nordisk\b|\bSpotify\b|\bBooking\.com\b|\bZalando\b|\bVolvo\b|\bScania\b|\bABB\b|\bCapgemini\b|\bOrange Labs?\b",re.I)
def km(a,b):
    la1,lo1,la2,lo2=map(math.radians,(*a,*b)); h=math.sin((la2-la1)/2)**2+math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return 6371*2*math.asin(math.sqrt(h))
def compute(items,geo,hubs):
    out={}
    for x in items:
        c=geo.get("cities",{}).get(f"{x.get('city')}, {x.get('country')}")
        r=dict(hub=None,km=None,where="?",tier=None)
        if c and hubs.get("hubs"):
            name,h=min(hubs["hubs"].items(),key=lambda kv:km(c,kv[1]["latlon"])); d=round(km(c,h["latlon"]))
            r.update(hub=name,km=d,tier=h["tier"],where="in" if d<=hubs["in_km"] else "near" if d<=hubs["near_km"] else "far")
        ind=x.get("industrial")
        if ind is None: ind=bool(IND.search(" ".join(str(x.get(k) or "") for k in ("title","lab","institution","source"))))
        r["industrial"]=bool(ind); r["pref"]=r["where"] in ("in","near") or r["industrial"]
        out[x["id"]]=r
    return out
def label(p):
    if not p: return ""
    w={"in":f"{p['hub']}","near":f"~{p['km']} km from {p['hub']}","far":f"far ({p['km']} km to {p['hub']})","?":"?"}[p["where"]]
    return ("🏙 " if p["where"] in ("in","near") else "")+w+(" · 🏭 industrial" if p["industrial"] else "")
if __name__=="__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    L=lambda f:json.load(open(f)) if os.path.exists(f) else []
    p=compute(L("seen.json")+L("archive.json")+L("labs.json"),json.load(open("geo.json")),json.load(open("hubs.json")))
    json.dump(p,open("prefs.json","w"),indent=1,ensure_ascii=False)
    for k,v in p.items(): print(f"{k[:44]:45} {label(v)}")
