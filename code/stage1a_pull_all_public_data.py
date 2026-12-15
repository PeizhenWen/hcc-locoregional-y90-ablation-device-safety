#!/usr/bin/env python3
"""
Stage 1A — Complete multi-regulatory public data pull for Study.

Adds to the initial snapshot (which is left untouched):
  1. 100% census of hepatic GEI (RFA) MAUDE reports (date-stratified + sorted pagination union)
  2. FDA recalls for hepatic RF ablation systems (GEI, ablation text) for 4-platform recall coverage
  3. Health Canada recalls-rappels.canada.ca keyword search + per-page detail parse (liver-directed devices)
  4. UK MHRA GOV.UK Content API detail fetch for every candidate alert + expanded device/brand query
  5. ClinicalTrials.gov v2: full 968-trial locoregional HCC pool + re-fetch of 5 pivotal RCTs
  6. PubMed E-utilities: abstracts of the pivotal RCT primary publications (benchmark provenance)
Every file is SHA-256 logged in _WORK/01_raw_data/DATA_MANIFEST_STAGE1.json.
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import gzip
import hashlib
import json
import re
import ssl
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK" / "01_raw_data"
PRI = RAW / "primary"
VAL = RAW / "validation"
CTX = ssl.create_default_context()
UA = {"User-Agent": "AcademicSafetyAudit/1.0 (mailto:researcher@example.org)"}
SAFE = '+:()"[]'


def http_get(url: str, timeout: int = 45, retries: int = 4):
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, b""
            if attempt == retries - 1:
                return e.code, b""
        except Exception:
            if attempt == retries - 1:
                return 0, b""
        time.sleep(1.5 * (attempt + 1))
    return 0, b""


def http_json(url: str, timeout: int = 45):
    st, b = http_get(url, timeout)
    if st != 200 or not b:
        return None
    return json.loads(b.decode("utf-8"))


# ------------------------------------------------------------------------------
# 1. GEI hepatic ablation MAUDE 100% census
# ------------------------------------------------------------------------------
GEI_Q = ('device.device_report_product_code:"GEI"+AND+(mdr_text.text:"LIVER"+OR+mdr_text.text:"HEPATIC"'
         '+OR+mdr_text.text:"HEPATOCELLULAR")+AND+mdr_text.text:"ABLATION"')


def paginate_event(q: str, extra: str = "") -> tuple[int, list]:
    base = "https://api.fda.gov/device/event.json?search=" + urllib.parse.quote(q, safe=SAFE)
    meta = http_json(base + "&limit=1" + extra)
    if not meta:
        return 0, []
    total = int(meta["meta"]["results"]["total"])
    recs = []
    for skip in range(0, total, 100):
        d = http_json(base + f"&limit=100&skip={skip}" + extra)
        res = (d or {}).get("results", [])
        recs.extend(res)
        if len(res) < 100:
            break
        time.sleep(0.15)
    return total, recs


def pull_gei_full():
    out = PRI / "maude_gei_hepatic_ablation_full.json.gz"
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[GEI] cached {len(d['records'])}/{d['total_api']}")
        return d
    meta = http_json("https://api.fda.gov/device/event.json?search=" + urllib.parse.quote(GEI_Q, safe=SAFE) + "&limit=1")
    total = int(meta["meta"]["results"]["total"])
    upd = meta["meta"].get("last_updated", "")
    by_key = {}
    # (a) date-stratified windows (each < 1,000)
    for lo, hi in [("19000101", "20101231"), ("20110101", "20151231"), ("20160101", "20201231"), ("20210101", "20271231")]:
        q = GEI_Q + f"+AND+date_received:[{lo}+TO+{hi}]"
        _, recs = paginate_event(q)
        for r in recs:
            by_key[str(r.get("mdr_report_key"))] = r
    # (b) full sorted pagination to capture any record lacking a parsable date_received
    _, recs = paginate_event(GEI_Q, extra="&sort=date_received:asc")
    for r in recs:
        by_key.setdefault(str(r.get("mdr_report_key")), r)
    _, recs = paginate_event(GEI_Q, extra="&sort=date_received:desc")
    for r in recs:
        by_key.setdefault(str(r.get("mdr_report_key")), r)
    # (c) union with initial snapshot
    with gzip.open(PRI / "maude_gei_hepatic_ablation.json.gz", "rt", encoding="utf-8") as f:
        for r in json.load(f)["records"]:
            by_key.setdefault(str(r.get("mdr_report_key")), r)
    payload = {"total_api": total, "last_updated": upd, "unique_mdr_keys": len(by_key),
               "records": sorted(by_key.values(), key=lambda r: str(r.get("mdr_report_key")))}
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[GEI] census {len(by_key)}/{total} (updated {upd})")
    return payload


# ------------------------------------------------------------------------------
# 2. FDA recalls for hepatic RF ablation (GEI + ablation description)
# ------------------------------------------------------------------------------
def pull_gei_recalls():
    out = PRI / "fda_recall_gei_ablation.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    q = 'product_code:"GEI"+AND+(product_description:"ablation"+OR+product_description:"Cool-tip"+OR+product_description:"LeVeen"+OR+product_description:"StarBurst")'
    base = "https://api.fda.gov/device/recall.json?search=" + urllib.parse.quote(q, safe=SAFE)
    meta = http_json(base + "&limit=1")
    total = int(meta["meta"]["results"]["total"]) if meta else 0
    recs = []
    for skip in range(0, total, 100):
        d = http_json(base + f"&limit=100&skip={skip}")
        recs.extend((d or {}).get("results", []))
        time.sleep(0.15)
    payload = {"total_api": total, "query": q, "records": recs}
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"[GEI recalls] {len(recs)}/{total}")
    return payload


# ------------------------------------------------------------------------------
# Liver-directed device lexicon (shared by HC + MHRA parsers)
# ------------------------------------------------------------------------------
PLATFORM_PATS = {
    "Y90_TARE": re.compile(r"(therasphere|sir-?spheres|sirtex|yttrium|\by-?90\b|radioemboli[sz]ation|selective internal radiation|qiremspheres|holmium)", re.I),
    "DEB_TACE_Embolic": re.compile(r"(dc bead|lc bead|hepasphere|embosphere|embozene|tandem microsphere|life ?pearl|drug[- ]eluting bead|embolic (microsphere|bead|particle|agent)|embolisation particle|embolization particle|microspheres? .{0,30}embol|chemoemboli[sz]ation|contour emboli|bead block)", re.I),
    "MWA": re.compile(r"(microwave ablation|neuwave|emprint|solero|amica|microthermx|microwave (generator|antenna|probe|system)|certus)", re.I),
    "RFA": re.compile(r"(radiofrequency ablation|radio frequency ablation|cool-?tip|starburst|leveen|rita medical|rf ablation (system|generator|electrode|needle))", re.I),
}
LIVER_PAT = re.compile(r"(liver|hepat|hcc|tace|transarterial|tumou?r ablation|soft tissue ablation)", re.I)
EXCLUDE_PAT = re.compile(r"(cardiac ablation|atrial|endometrial|varicose|venous|uterine fibroid|renal denervation|cardiac catheter|electrophysiolog|thyroid nodule)", re.I)


def classify_platforms(text: str) -> list:
    hits = [k for k, p in PLATFORM_PATS.items() if p.search(text or "")]
    if EXCLUDE_PAT.search(text or "") and not any(k in hits for k in ("Y90_TARE",)):
        # keep only if an explicit liver/tumour context co-occurs
        if not LIVER_PAT.search(text or ""):
            return []
    return hits


# ------------------------------------------------------------------------------
# 3. Health Canada recalls (recalls-rappels.canada.ca)
# ------------------------------------------------------------------------------
HC_TERMS = [
    "TheraSphere", "SIR-Spheres", "Sirtex", "yttrium", "radioembolization", "microspheres",
    "DC Bead", "LC Bead", "HepaSphere", "Embosphere", "Embozene", "LifePearl", "embolic",
    "embolization", "microwave ablation", "NeuWave", "Emprint", "Solero", "Amica",
    "radiofrequency ablation", "Cool-tip", "StarBurst", "LeVeen", "ablation",
]


def parse_hc_page(href: str):
    url = f"https://recalls-rappels.canada.ca{href}"
    st, data = http_get(url, timeout=30, retries=3)
    if st != 200 or not data:
        return None
    soup = BeautifulSoup(data.decode("utf-8", errors="ignore"), "lxml")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else ""
    main = soup.find("main") or soup
    text = "\n".join(line.strip() for line in main.get_text("\n").splitlines() if line.strip())

    def grab(label):
        m = re.search(label + r"\s*\n\s*([^\n]+)", text, re.I)
        return m.group(1).strip() if m else ""

    start_m = re.search(r"Recall start date:?\s*\n?\s*([A-Za-z]+\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})", text, re.I)
    start_iso = ""
    if start_m:
        for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
            try:
                start_iso = dt.datetime.strptime(start_m.group(1).strip(), fmt).strftime("%Y-%m-%d")
                break
            except Exception:
                pass
    pub_m = re.search(r"(\d{4}-\d{2}-\d{2})", grab(r"Original published date:?") or "")
    issue_m = re.search(r"\nIssue\n(.+?)(?:\nRecall start date|\nAdditional information|\nWhat to do|\nAffected products)", text, re.S)
    issue = re.sub(r"\s+", " ", issue_m.group(1)).strip() if issue_m else ""
    brands = grab(r"Brand\(s\)")
    companies = grab(r"Companies")
    combined = " | ".join([title, brands, companies, issue, text[:4000]])
    return {
        "hc_path": href, "url": url, "title": title,
        "ra_id": grab(r"Identification number"), "recall_class": grab(r"Recall class"),
        "category": grab(r"Category"), "companies": grab(r"Companies"),
        "recall_start_date": start_iso, "original_published_date": pub_m.group(1) if pub_m else "",
        "issue_text": issue[:1500], "page_text_excerpt": text[:3000],
        "platforms": classify_platforms(combined),
    }


def pull_health_canada():
    out = VAL / "health_canada_liver_directed_recalls.json.gz"
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[HC] cached {d['confirmed_count']} confirmed liver-directed device recalls")
        return d
    links = {}
    for term in HC_TERMS:
        for page in range(0, 15):
            u = ("https://recalls-rappels.canada.ca/en/search/site?search_api_fulltext="
                 + urllib.parse.quote(term) + f"&f%5B0%5D=category%3A144&page={page}")
            st, data = http_get(u, timeout=30, retries=2)
            if st != 200 or not data:
                break
            found = set(re.findall(r'href="(/en/alert-recall/[^"?#]+)', data.decode("utf-8", "ignore")))
            for h in found:
                links.setdefault(h, set()).add(term)
            if len(found) < 10:
                break
            time.sleep(0.2)
    print(f"[HC] {len(links)} candidate pages from {len(HC_TERMS)} terms")
    parsed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(parse_hc_page, sorted(links)):
            if res:
                res["search_terms"] = sorted(links[res["hc_path"]])
                parsed.append(res)
    confirmed = [r for r in parsed if r["platforms"]]
    payload = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "search_terms": HC_TERMS, "candidate_pages": len(links), "pages_parsed": len(parsed),
               "confirmed_count": len(confirmed), "all_parsed": parsed}
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[HC] parsed {len(parsed)} -> {len(confirmed)} liver-directed platform matches")
    return payload


# ------------------------------------------------------------------------------
# 4. UK MHRA GOV.UK alerts (search + content API)
# ------------------------------------------------------------------------------
MHRA_EXTRA_Q = ['TheraSphere', 'SIR-Spheres', 'Sirtex', 'yttrium', 'microspheres', 'HepaSphere', 'Embosphere',
                'Embozene', '"DC Bead"', 'LifePearl', 'NeuWave', 'Emprint', 'Solero', '"microwave ablation"',
                '"Cool-tip"', 'LeVeen', 'StarBurst', '"radiofrequency ablation"', 'embolic', 'ablation']


def pull_uk_mhra():
    out = VAL / "uk_mhra_liver_directed_details.json.gz"
    if out.exists():
        with gzip.open(out, "rt", encoding="utf-8") as f:
            d = json.load(f)
        print(f"[MHRA] cached {d['pages_fetched']} pages / {len(d['entries'])} entries")
        return d
    pages = {}
    core = json.loads((VAL / "uk_mhra_locoregional_alerts.json").read_text(encoding="utf-8"))
    for x in core.get("results", []):
        if x.get("link"):
            pages[x["link"]] = {"query": "step0_core", "title": x.get("title"), "public_timestamp": x.get("public_timestamp")}
    for q in MHRA_EXTRA_Q:
        u = ("https://www.gov.uk/api/search.json?filter_content_store_document_type=medical_safety_alert&count=500&q="
             + urllib.parse.quote(q))
        d = http_json(u) or {}
        for x in d.get("results", []):
            if x.get("link") and x["link"] not in pages:
                pages[x["link"]] = {"query": q, "title": x.get("title"), "public_timestamp": x.get("public_timestamp")}
        time.sleep(0.2)
    print(f"[MHRA] fetching content for {len(pages)} pages")

    def fetch(lnk):
        return lnk, http_json(f"https://www.gov.uk/api/content{lnk}", timeout=30)

    raw = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for lnk, d in ex.map(fetch, list(pages)):
            if d:
                raw[lnk] = d
    entries = []
    for lnk, d in raw.items():
        title = d.get("title") or ""
        first_pub = (d.get("first_published_at") or d.get("public_updated_at") or "")[:10]
        body = (d.get("details") or {}).get("body") or ""
        soup = BeautifulSoup(body, "lxml")
        blocks = []
        heads = soup.find_all(["h2", "h3", "h4"])
        if "field safety notice" in title.lower() and heads:
            for h in heads:
                parts = [h.get_text(" ", strip=True)]
                sib = h.find_next_sibling()
                while sib is not None and sib.name not in ("h2", "h3", "h4"):
                    parts.append(sib.get_text(" ", strip=True))
                    sib = sib.find_next_sibling()
                blocks.append(("Weekly_FSN_Entry", parts[0], " | ".join(p for p in parts if p)))
        else:
            blocks.append(("Standalone_Alert", title, f"{title} | {d.get('description','')} | {soup.get_text(' ', strip=True)}"))
        for cat, head, txt in blocks:
            plats = classify_platforms(txt)
            if not plats:
                continue
            ref_m = re.search(r"MHRA reference:?\s*([0-9/A-Za-z.-]+)", txt, re.I)
            entries.append({"page_link": lnk, "page_title": title, "first_published": first_pub,
                            "category": cat, "heading": head[:200], "platforms": plats,
                            "liver_context": bool(LIVER_PAT.search(txt)),
                            "mhra_ref": ref_m.group(1) if ref_m else "", "text_excerpt": txt[:1500]})
    payload = {"retrieved_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "candidate_pages": len(pages), "pages_fetched": len(raw), "entries": entries,
               "page_index": pages}
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"[MHRA] {len(raw)} pages -> {len(entries)} platform-matched entries")
    return payload


# ------------------------------------------------------------------------------
# 5. ClinicalTrials.gov v2 pool + 5 pivotal RCTs
# ------------------------------------------------------------------------------
def pull_ctgov():
    out = VAL / "ctgov_locoregional_hcc_pool.json.gz"
    if not out.exists():
        base = ("https://clinicaltrials.gov/api/v2/studies?query.cond=Hepatocellular+Carcinoma&query.intr="
                "TheraSphere+OR+SIR-Spheres+OR+Yttrium-90+OR+TACE+OR+radiofrequency+ablation+OR+microwave+ablation"
                "&countTotal=true&pageSize=1000&fields=protocolSection.identificationModule,protocolSection.statusModule,"
                "protocolSection.designModule,protocolSection.armsInterventionsModule.interventions,hasResults")
        studies, token, total = [], None, None
        while True:
            d = http_json(base + (f"&pageToken={token}" if token else ""), timeout=60)
            total = d.get("totalCount", total)
            studies.extend(d.get("studies", []))
            token = d.get("nextPageToken")
            if not token:
                break
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump({"totalCount": total, "studies": studies}, f)
        print(f"[CT.gov] pool {len(studies)}/{total}")
    out2 = VAL / "ctgov_5_pivotal_rcts_full_stage1.json"
    if not out2.exists():
        rcts = []
        for n in ["NCT01482442", "NCT01135056", "NCT01556490", "NCT00261378", "NCT02582034"]:
            rcts.append(http_json(f"https://clinicaltrials.gov/api/v2/studies/{n}"))
        out2.write_text(json.dumps(rcts, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------
# 6. PubMed abstracts of pivotal RCT primary publications (benchmark provenance)
# ------------------------------------------------------------------------------
RCT_PMIDS = {"SARAH": "29107679", "SIRveNIB": "29498924", "PRECISION V": "19908093", "DOSISPHERE-01": "33166497"}


def pull_rct_abstracts():
    out = VAL / "pubmed_pivotal_rct_abstracts.json"
    if out.exists():
        return
    st, b = http_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "id": ",".join(RCT_PMIDS.values()), "retmode": "xml"}))
    root = ET.fromstring(b)
    recs = {}
    for a in root.findall(".//PubmedArticle"):
        pmid = a.findtext(".//MedlineCitation/PMID")
        abst = []
        for t in a.findall(".//Abstract/AbstractText"):
            lab = t.get("Label") or ""
            abst.append(((lab + ": ") if lab else "") + "".join(t.itertext()).strip())
        recs[pmid] = {"pmid": pmid, "title": "".join(a.find(".//ArticleTitle").itertext()),
                      "journal": a.findtext(".//Journal/ISOAbbreviation"), "year": a.findtext(".//PubDate/Year"),
                      "abstract": " ".join(abst)}
    out.write_text(json.dumps({"trial_to_pmid": RCT_PMIDS, "records": recs}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[PubMed] {len(recs)} pivotal RCT abstracts")


def write_manifest():
    files = []
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt", "DATA_MANIFEST_STAGE1.json"):
            files.append({"rel_path": str(p.relative_to(RAW)), "bytes": p.stat().st_size,
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (RAW / "DATA_MANIFEST_STAGE1.json").write_text(json.dumps(
        {"topic_id": "study", "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "n_files": len(files), "total_mb": round(sum(f["bytes"] for f in files) / 1048576, 3), "files": files}, indent=1),
        encoding="utf-8")
    print(f"[manifest] {len(files)} files")


def main():
    pull_gei_full()
    pull_gei_recalls()
    pull_ctgov()
    pull_rct_abstracts()
    pull_uk_mhra()
    pull_health_canada()
    write_manifest()


if __name__ == "__main__":
    main()
