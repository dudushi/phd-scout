"""Apply an "[apps]" issue (sent from the website) to applications.json.

Run by .github/workflows/applications.yml when Kevin (the repo owner) opens an issue whose
title starts with "[apps]". The issue body holds a ```json block:
  {"applications": [{"id": "<position or lab id>", "status": "applied", "notes": "..."}]}
Writes applications.json and prints a Markdown summary (posted back as an issue comment).
"""
import datetime, json, os, re, sys
from zoneinfo import ZoneInfo

STATUSES = ["planned", "emailed", "applied", "interview", "offer", "accepted", "rejected", "withdrawn", "remove"]
TODAY = datetime.datetime.now(ZoneInfo("Europe/Rome")).date().isoformat()
J = lambda f, d: json.load(open(f, encoding="utf-8")) if os.path.exists(f) else d

ev = json.load(open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8"))
body = ev["issue"].get("body") or ""
m = re.search(r"```json\s*(\{.*?\})\s*```", body, re.S)
if not m:
    print("Could not find a ```json block in the issue body. Nothing changed."); sys.exit(1)
try:
    req = json.loads(m.group(1)).get("applications", [])
except Exception as e:
    print(f"The JSON block is not valid ({e}). Nothing changed."); sys.exit(1)

pos = {x["id"]: x for x in J("archive.json", []) + J("seen.json", [])}
labs = {x["id"]: x for x in J("labs.json", [])}
apps = J("applications.json", [])
by = {a["id"]: a for a in apps}
out, bad = [], []
for r in req:
    i, st = (r.get("id") or "").strip(), (r.get("status") or "").strip().lower()
    if i not in pos and i not in labs:
        bad.append(f"`{i}`: unknown id"); continue
    if st not in STATUSES:
        bad.append(f"`{i}`: unknown status `{st}` (use {', '.join(STATUSES)})"); continue
    src = pos.get(i) or labs[i]
    title = src.get("title") or src.get("pi") or i
    if st == "remove":
        if i in by: apps.remove(by.pop(i)); out.append(f"- removed **{title}**")
        continue
    a = by.get(i)
    if a is None:
        a = dict(id=i, kind="position" if i in pos else "lab", title=title, institution=src.get("institution", ""),
                 status=st, date=TODAY, notes="", history=[])
        apps.append(a); by[i] = a
    old = a.get("status")
    a.setdefault("history", [])
    if not a["history"] and old and old != st:      # keep the state it had before tracking started
        a["history"].append(dict(date=a.get("date", ""), status=old))
    a.update(status=st, date=r.get("date") or TODAY, kind=a.get("kind") or ("position" if i in pos else "lab"), title=title)
    note = (r.get("notes") or "").strip()
    if note: a["notes"] = (a.get("notes", "") + (" | " if a.get("notes") else "") + f"{a['date']}: {note}")
    a["history"].append(dict(date=a["date"], status=st, **({"notes": note} if note else {})))
    out.append(f"- **{title}**: {old + ' -> ' if old and old != st else ''}**{st}**" + (f" ({note})" if note else ""))

order = {s: k for k, s in enumerate(["offer", "interview", "applied", "emailed", "planned", "accepted", "rejected", "withdrawn"])}
apps.sort(key=lambda a: (order.get(a.get("status"), 9), a.get("date", "")))
json.dump(apps, open("applications.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("Updated `applications.json`:\n" + ("\n".join(out) or "- nothing") + ("\n\nSkipped:\n" + "\n".join(f"- {b}" for b in bad) if bad else "")
      + "\n\nThe site redeploys in about a minute; the nightly scout acts on these statuses at 05:00.")
