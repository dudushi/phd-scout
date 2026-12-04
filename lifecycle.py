"""Lifecycle of positions and labs in phd-scout. Run every night BEFORE build.py.

Positions (seen.json = open ones only):
  - deadline passed                          -> moved to archive.json (reason "deadline passed")
  - no deadline and not re-verified 60 days  -> moved to archive.json (reason "stale")
  Positions are never forgotten: archive.json keeps them, so they are never re-reported as new.

Labs (labs.json, never deleted):
  - an archived position with fit >= KEEP_FIT promotes its lab into labs.json with
    lifecycle "watch" (or adds a past_calls entry to the lab already there), so the
    scout keeps checking that lab for the next call.
  - lifecycle: active (default) | watch | dormant. dormant = fit < 6 and not checked
    for 90 days. Dormant labs leave the main tables but stay in LABS.md and labs.json.
  - next_check: fit >= 8 every 7 days, fit 6-7 every 14 days, otherwise every 30 days.
    Labs due tonight are written to due_checks.json for the agent.

Kevin's own tracking: applications.json (edited by Kevin, never by the scout).
Profile: if profile.md changed since the last run, state.json says rescore_all = true.
"""
import datetime, hashlib, json, os, re
from zoneinfo import ZoneInfo

R = os.path.dirname(os.path.abspath(__file__)); os.chdir(R)
TODAY = datetime.datetime.now(ZoneInfo("Europe/Rome")).date()
if os.environ.get("SCOUT_TODAY"):            # for testing: SCOUT_TODAY=2026-12-08
    TODAY = datetime.date.fromisoformat(os.environ["SCOUT_TODAY"])
TS = TODAY.isoformat()
KEEP_FIT = 7          # an expired call with fit >= 7 keeps its lab on the watch list
STALE_DAYS = 60       # no deadline + not re-verified for this long -> archived
DORMANT_DAYS = 90


def J(f, d):
    return json.load(open(f)) if os.path.exists(f) else d


def W(f, o):
    json.dump(o, open(f, "w"), indent=1, ensure_ascii=False)


D = lambda s: datetime.date.fromisoformat(s) if s else None
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]

seen = J("seen.json", [])
labs = J("labs.json", [])
archive = J("archive.json", [])
apps = J("applications.json", [])
state = J("state.json", {})
arch_ids = {a["id"] for a in archive}
summary = dict(date=TS, archived=[], promoted_labs=[], dormant=[], due_checks=[])

# ---------------- positions ----------------
keep = []
for s in seen:
    dl = D(s.get("deadline"))
    last = D(s.get("last_verified") or s.get("first_seen")) or TODAY
    reason = None
    if dl and dl < TODAY:
        reason = "deadline passed"
    elif not dl and (TODAY - last).days > STALE_DAYS:
        reason = f"no deadline, not re-verified for {STALE_DAYS} days"
    if not reason:
        keep.append(s); continue
    lab_kept = (s.get("fit") or 0) >= KEEP_FIT
    if s["id"] not in arch_ids:
        archive.append({**s, "archived_on": TS, "archive_reason": reason, "lab_kept": lab_kept})
        arch_ids.add(s["id"])
    summary["archived"].append(s["id"])
    if lab_kept:
        call = dict(id=s["id"], title=s["title"], deadline=s.get("deadline"), fit=s.get("fit"), url=s.get("url"))
        # match an existing lab: same institution and the lab/PI name appears in the position's lab field
        match = None
        for l in labs:
            if l.get("institution") == s.get("institution") and (
                    l.get("pi", "") and l["pi"].split()[-1] in s.get("lab", "")
                    or l.get("lab", "") and l["lab"] in s.get("lab", "")
                    or s["id"] in [c["id"] for c in l.get("past_calls", [])]):
                match = l; break
        if match is None:
            match = dict(id="watch-" + slug(s.get("lab") or s["institution"]), pi=s.get("lab", ""), lab=s.get("lab", ""),
                         institution=s.get("institution", ""), city=s.get("city", ""), country=s.get("country", ""),
                         track="A", fit=s.get("fit"), topics=s.get("topics", []),
                         why=f"Posted a strong-fit PhD call ({s['title']}); watch for the next one.",
                         recent_papers=[], page_url=s.get("url", ""), openings_page=s.get("url", ""),
                         hook="", first_seen=TS, last_checked=TS, status="past call expired; watching for the next")
            labs.append(match)
        match.setdefault("past_calls", [])
        if s["id"] not in [c["id"] for c in match["past_calls"]]:
            match["past_calls"].append(call)
        if match.get("lifecycle") in (None, "active", "dormant"):
            match["lifecycle"] = "watch"
        summary["promoted_labs"].append(match["id"])
seen = keep

# ---------------- labs ----------------
for l in labs:
    l.setdefault("lifecycle", "active")
    fit = l.get("fit") or 0
    last = D(l.get("last_checked")) or TODAY
    if fit < 6 and (TODAY - last).days > DORMANT_DAYS and l["lifecycle"] != "watch":
        if l["lifecycle"] != "dormant": summary["dormant"].append(l["id"])
        l["lifecycle"] = "dormant"
    every = 7 if fit >= 8 else 14 if fit >= 6 else 30
    l["next_check"] = (last + datetime.timedelta(days=every)).isoformat()
    if l["lifecycle"] != "dormant" and D(l["next_check"]) <= TODAY:
        summary["due_checks"].append(dict(id=l["id"], pi=l.get("pi"), openings_page=l.get("openings_page") or l.get("page_url")))

# ---------------- profile ----------------
h = hashlib.sha256(open("profile.md", "rb").read()).hexdigest()[:16] if os.path.exists("profile.md") else ""
summary["rescore_all"] = state.get("profile_hash") != h
state.update(profile_hash=h, last_lifecycle=TS)

# ---------------- write ----------------
W("seen.json", seen); W("labs.json", labs); W("archive.json", archive); W("state.json", state)
W("due_checks.json", summary["due_checks"])
if not os.path.exists("applications.json"): W("applications.json", apps)

rows = sorted(archive, key=lambda a: (a.get("archived_on", ""), a.get("deadline") or ""), reverse=True)
md = f"# Archive (updated {TS})\n\nPositions whose deadline passed or that went stale. They are never re-reported as new. " \
     f"Calls with fit >= {KEEP_FIT} keep their lab on the watch list in LABS.md.\n\n" \
     "| Archived | Fit | Title | Lab / PI | City | Country | Deadline | Reason | Lab kept? |\n|---|---|---|---|---|---|---|---|---|\n"
for a in rows:
    md += f"| {a.get('archived_on','')} | {a.get('fit','')} | [{a['title']}]({a.get('url','')}) | {a.get('lab','')} | {a.get('city','')} | " \
          f"{a.get('country','')} | {a.get('deadline') or 'not stated'} | {a.get('archive_reason','')} | {'yes (watch)' if a.get('lab_kept') else 'no'} |\n"
open("ARCHIVE.md", "w").write(md)
print(json.dumps(summary, ensure_ascii=False))
