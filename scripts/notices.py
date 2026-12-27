"""Livestock-health notices for Uganda: disease outbreaks, quarantines and vaccination calls.

Collects announcements from official and trusted news sources, keeps only those about
animal disease or its control in Uganda, and writes them as JSON. Each notice keeps the
source's own title, date and link: nothing is rewritten or summarised, so the farmer
always sees what the source said and can open it.

Standard library only, so the same file runs in the agent, in tests and as a scheduled
job (GitHub Actions in the public demo repo):

    python domain/services/notices.py --out notices.json

Sources (see SOURCES): the websites of MAAIF and other government bodies (OFFICIAL_BODIES), a Google News search limited to Ugandan
livestock-disease news (which carries the Daily Monitor, New Vision, Nile Post,
allAfrica and others), and allAfrica's Uganda headlines. A source that fails is
reported in the output and skipped; if every source fails, the previous notices are
kept rather than replaced with an empty list.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import email.utils
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, Iterable, List, Optional, Tuple

def _gnews(q: str) -> str:
    return "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": q + " when:90d", "hl": "en-UG", "gl": "UG", "ceid": "UG:en"})


# Government bodies whose own posts can carry livestock notices. Each is read through its
# site feed, older feed pages and site-search feeds (standard on WordPress sites); a body
# whose site has no feed simply shows as failing in the job's output.
OFFICIAL_BODIES: List[Dict] = [
    {"id": "maaif", "body": "MAAIF", "site": "https://www.agriculture.go.ug", "pages": 4,
     "search": ["foot and mouth", "livestock", "cattle", "vaccination", "quarantine", "animal disease"]},
    # The ministry's site-search links do not return a feed (even repaired, nothing can be read);
    # its main feed gives its latest posts.
    {"id": "moh", "body": "Ministry of Health", "site": "https://health.go.ug", "pages": 1, "search": []},
    # The DDA site does not answer from the job's servers (it times out), so its posts are also
    # looked up through Google News ("via_news").
    {"id": "dda", "body": "Dairy Development Authority", "site": "https://www.dda.go.ug", "pages": 1, "search": ["milk", "dairy"],
     "via_news": True},
    {"id": "nagrc", "body": "NAGRC&DB", "site": "https://www.nagrc.go.ug", "pages": 1, "search": ["cattle", "insemination"]},
    # The National Drug Authority's site refuses automated requests (HTTP 403), so it is not read.
    # NARO's server has refused the feed request (HTTP 415); fetch() retries with plainer headers,
    # and its posts are also looked up through Google News.
    {"id": "naro", "body": "NARO", "site": "https://www.naro.go.ug", "pages": 1, "search": ["livestock", "cattle"],
     "via_news": True},
    {"id": "uwa", "body": "Uganda Wildlife Authority", "site": "https://www.ugandawildlife.org", "pages": 1,
     "search": ["livestock", "cattle", "anthrax"]},
    # The Media Centre's search feed returns malformed XML, so only its main feed is read.
    {"id": "umc", "body": "Uganda Media Centre", "site": "https://www.mediacentre.go.ug", "pages": 1, "search": []},
]


def _official_sources() -> List[Dict[str, str]]:
    out = []
    for b in OFFICIAL_BODIES:
        host = urllib.parse.urlparse(b["site"]).netloc.replace("www.", "")
        base = {"kind": "official", "body": b["body"]}
        out.append({**base, "id": b["id"], "name": f"{b['body']} ({host})", "url": b["site"] + "/feed/"})
        out += [{**base, "id": f"{b['id']}_p{n}", "name": f"{b['body']} ({host}), older posts page {n}",
                 "url": f"{b['site']}/feed/?paged={n}"} for n in range(2, b["pages"] + 2) if b["pages"] > 1]
        out += [{**base, "id": f"{b['id']}_s{i}", "name": f"{b['body']} ({host}), site search: {q}",
                 "url": b["site"] + "/?" + urllib.parse.urlencode({"s": q, "feed": "rss2"})}
                for i, q in enumerate(b["search"])]
        if b.get("via_news"):
            out.append({**base, "id": f"{b['id']}_news", "name": f"{b['body']} ({host}), via Google News",
                        "url": "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                            {"q": f"site:{host}", "hl": "en-UG", "gl": "UG", "ceid": "UG:en"})})
    return out


SOURCES: List[Dict[str, str]] = [
    *_official_sources(),
    {"id": "gnews_fmd", "name": "Google News: FMD in Uganda", "kind": "news",
     "url": _gnews('Uganda ("foot and mouth" OR "foot-and-mouth" OR FMD)')},
    {"id": "gnews_diseases", "name": "Google News: other animal diseases in Uganda", "kind": "news",
     "url": _gnews('Uganda (anthrax OR "lumpy skin" OR CBPP OR "East Coast Fever" OR "Rift Valley fever" OR "swine fever" '
                   'OR "bird flu" OR "avian influenza" OR PPR OR rabies OR trypanosomiasis)')},
    {"id": "gnews_control", "name": "Google News: livestock quarantines and vaccination in Uganda", "kind": "news",
     "url": _gnews('Uganda (livestock OR cattle OR animals) (quarantine OR vaccination OR "movement ban" OR outbreak OR MAAIF)')},
    {"id": "allafrica", "name": "allAfrica: Uganda", "kind": "news",
     "url": "https://allafrica.com/tools/headlines/rdf/uganda/headlines.rdf"},
]

# Animal diseases: naming one is enough.
_DISEASE = re.compile(
    r"foot[- ]and[- ]mouth|\bFMD\b|anthrax|lumpy skin|\bCBPP\b|contagious bovine|east coast fever|\bECF\b|"
    r"rift valley|rabies|brucell|peste des petits|\bPPR\b|swine fever|\bASF\b|avian influenza|bird flu|"
    r"newcastle disease|trypanosom|tsetse|acaricide|\bticks?\b|nagana|redwater|heartwater",
    re.I)
# General control words count only when the headline is about animals (a travel
# quarantine for people is not a livestock notice).
_CONTROL = re.compile(r"quarantine|vaccinat|outbreak|movement ban|bans? .{0,20}movement|market closure|clos\w* .{0,25}markets?", re.I)
_ANIMAL = re.compile(r"\b(cattle|cows?|calves|bulls?|livestock|animals?|herds?|pigs?|piggery|goats?|sheep|poultry|chickens?|birds?|"
                     r"dogs?|farmers?|veterinar\w*|vets?|MAAIF|dairy|milk|abattoirs?|slaughter)\b", re.I)
# Google News items are kept only from these publishers (official bodies, Ugandan
# outlets and international wires). allAfrica and the MAAIF feed are sources in their own right.
TRUSTED_PUBLISHERS = (
    "monitor", "new vision", "newvision", "nile post", "nilepost", "uganda radio network", "uganda radionetwork",
    "chimpreports", "independent", "uganda media centre", "ubc", "kampala post", "pml daily", "observer",
    "ntv uganda", "nbs", "the eastafrican", "reuters", "associated press", "xinhua", "allafrica",
    "ministry of agriculture", "maaif", "fao", "woah", "world organisation for animal health", "who",
)
# Human-only health stories that share words with the topic list.
_EXCLUDE = re.compile(r"\bebola\b|\bmarburg\b|\bmpox\b|\bcholera\b|\bmalaria\b|\bpolio\b|\bmeasles\b|covid|\bsudan virus\b", re.I)

UGANDA_DISTRICTS = [
    "Abim", "Adjumani", "Agago", "Alebtong", "Amolatar", "Amudat", "Amuria", "Amuru", "Apac", "Arua", "Budaka",
    "Bududa", "Bugiri", "Bugweri", "Buhweju", "Buikwe", "Bukedea", "Bukomansimbi", "Bukwo", "Bulambuli", "Buliisa",
    "Bundibugyo", "Bunyangabu", "Bushenyi", "Busia", "Butaleja", "Butambala", "Butebo", "Buvuma", "Buyende",
    "Dokolo", "Gomba", "Gulu", "Hoima", "Ibanda", "Iganga", "Isingiro", "Jinja", "Kaabong", "Kabale", "Kabarole",
    "Kaberamaido", "Kagadi", "Kakumiro", "Kalaki", "Kalangala", "Kaliro", "Kalungu", "Kampala", "Kamuli",
    "Kamwenge", "Kanungu", "Kapchorwa", "Kapelebyong", "Karenga", "Kasanda", "Kassanda", "Kasese", "Katakwi",
    "Kayunga", "Kazo", "Kibaale", "Kiboga", "Kibuku", "Kikuube", "Kiruhura", "Kiryandongo", "Kisoro", "Kitagwenda",
    "Kitgum", "Koboko", "Kole", "Kotido", "Kumi", "Kwania", "Kween", "Kyankwanzi", "Kyegegwa", "Kyenjojo",
    "Kyotera", "Lamwo", "Lira", "Luuka", "Luwero", "Lwengo", "Lyantonde", "Madi-Okollo", "Manafwa", "Maracha",
    "Masaka", "Masindi", "Mayuge", "Mbale", "Mbarara", "Mitooma", "Mityana", "Moroto", "Moyo", "Mpigi", "Mubende",
    "Mukono", "Nabilatuk", "Nakapiripirit", "Nakaseke", "Nakasongola", "Namayingo", "Namisindwa", "Namutumba",
    "Napak", "Nebbi", "Ngora", "Ntoroko", "Ntungamo", "Nwoya", "Obongi", "Omoro", "Otuke", "Oyam", "Pader",
    "Pakwach", "Pallisa", "Rakai", "Rubanda", "Rubirizi", "Rukiga", "Rukungiri", "Rwampara", "Sembabule",
    "Serere", "Sheema", "Sironko", "Soroti", "Terego", "Tororo", "Wakiso", "Yumbe", "Zombo",
]
_DISTRICT_RE = re.compile(r"\b(" + "|".join(re.escape(d) for d in UGANDA_DISTRICTS) + r")\b")

_CATEGORY = [
    ("quarantine", re.compile(r"quarantine|movement ban|bans? .{0,25}movement|ban on .{0,25}movement|markets? (closed|closure)|clos\w* .{0,25}markets?", re.I)),
    ("vaccination", re.compile(r"vaccinat|\bjabs?\b", re.I)),
    ("outbreak", re.compile(r"outbreak|confirm\w* (case|cases)|suspected|(foot[- ]and[- ]mouth|\bFMD\b|anthrax|lumpy skin|rabies|"
                            r"swine fever|\bASF\b|\bPPR\b|CBPP|rift valley|bird flu|avian influenza).{0,40}(\bhits?\b|\bkills?\b|"
                            r"\bdead\b|deaths?|strikes?|spread|cases)|(\bdead\b|deaths?|\bkills?\b).{0,40}(cattle|cows|animals|pigs|goats|people)", re.I)),
]

MAX_AGE_DAYS = 90      # news items only
MAX_ITEMS = 40         # news items only
MAX_OFFICIAL = 5       # the latest livestock posts from each government body, however old
_UA = "DSTUganda-notices/1.0 (+https://github.com/edgarmutungisa/demo)"


def _text(el: Optional[ET.Element]) -> str:
    return (el.text or "").strip() if el is not None else ""


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def _parse_date(s: str) -> Optional[dt.datetime]:
    s = (s or "").strip()
    if not s:
        return None
    try:
        d = email.utils.parsedate_to_datetime(s)
    except (TypeError, ValueError):
        d = None
    if d is None:
        try:
            d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        except ValueError:
            return None
    return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)


_BARE_AMP = re.compile(r"&(?!#\d+;|#x[0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


def _repair_xml(xml_text: str) -> str:
    """Fix what breaks some government sites' feeds: text before the XML, control characters,
    bare ampersands and HTML-only entities such as &nbsp; or &rsquo;."""
    start = min((i for i in (xml_text.find("<?xml"), xml_text.find("<rss"), xml_text.find("<feed"), xml_text.find("<rdf"))
                 if i >= 0), default=0)
    t = _CTRL.sub("", xml_text[start:])
    t = _BARE_AMP.sub("&amp;", t)

    def ent(m):
        name = m.group(1)
        if name in _XML_ENTITIES:
            return m.group(0)
        ch = html.unescape(f"&{name};")
        return f"&#{ord(ch)};" if len(ch) == 1 else "&amp;" + name + ";"
    return re.sub(r"&([A-Za-z][A-Za-z0-9]*);", ent, t)


def _items_by_pattern(xml_text: str) -> List[ET.Element]:
    """Last resort for a feed that is still not valid XML: read each <item> on its own."""
    out = []
    for block in re.findall(r"<item\b.*?</item>", xml_text, flags=re.S | re.I):
        try:
            out.append(ET.fromstring(_repair_xml(block)))
        except ET.ParseError:
            continue
    return out


def parse_feed(xml_text: str) -> List[dict]:
    """RSS 2.0, RSS 1.0 (RDF) or Atom -> [{title, link, published, summary}].
    Malformed feeds are repaired where possible; items that still cannot be read are skipped."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        try:
            root = ET.fromstring(_repair_xml(xml_text))
        except ET.ParseError:
            items_found = _items_by_pattern(xml_text)
            if not items_found:
                raise
            root = ET.Element("rss")
            root.extend(items_found)
    items: List[dict] = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if tag not in ("item", "entry"):
            continue
        kids = {c.tag.split("}")[-1]: c for c in el}
        link = _text(kids.get("link"))
        if not link and kids.get("link") is not None:
            link = kids["link"].get("href", "")
        date = (_text(kids.get("pubDate")) or _text(kids.get("date")) or _text(kids.get("published"))
                or _text(kids.get("updated")))
        source_el = kids.get("source")
        items.append({
            "title": _strip_html(_text(kids.get("title"))),
            "link": link.strip(),
            "published": _parse_date(date),
            "summary": _strip_html(_text(kids.get("description")) or _text(kids.get("summary"))
                                   or _text(kids.get("encoded")))[:600],
            "publisher": _text(source_el) if source_el is not None else "",
        })
    return items


# For the ministry's own posts: any post whose headline is about livestock counts.
_LIVESTOCK_TITLE = re.compile(r"\b(cattle|cows?|calves|bulls?|livestock|animals?|herds?|pigs?|piggery|goats?|sheep|poultry|chickens?|"
                              r"dogs?|veterinar\w*|vets?|dairy|milk|abattoirs?|slaughter\w*|beef|pastures?|ranch\w*|acaricides?|"
                              r"ticks?|fodder|hides|animal feeds?|breeding|artificial insemination)\b", re.I)


_MINISTRY_NAME = re.compile(r"(the\s+)?Ministry of Agriculture,?\s+Animal Industry,?\s+and\s+Fisheries(\s*\(MAAIF\))?", re.I)
# Administrative posts are not farmer notices.
_ADMIN = re.compile(r"\b(job|jobs|advert\w*|recruitment|recruit\w*|vacanc\w*|tenders?|procurement|bids?|pre[- ]bid|"
                    r"expression of interest|shortlist\w*|interviews?|consultan\w*|terms of reference|internship|"
                    r"accreditation|specifications?|suppliers?|vendors?|APIs?|intermediates|process development|"
                    r"call for (research )?proposals|proposals|grants? application)\b", re.I)


def classify(title: str, summary: str = "", official: bool = False) -> Optional[dict]:
    """Return {category, districts} if this is a Ugandan livestock notice, else None.

    News must be about animal health in Uganda. A MAAIF post counts when it is about animal
    health or its headline is about livestock. The label comes from the headline only."""
    if official:
        # The ministry's posts are judged on the headline alone (without the ministry's own name,
        # "...Animal Industry and Fisheries"), because summaries mention many topics.
        title = _MINISTRY_NAME.sub(" ", title)
        if _ADMIN.search(title):
            return None
        summary = ""
    text = f"{title} {summary}"
    relevant = bool(_DISEASE.search(text)) or (bool(_CONTROL.search(text)) and bool(_ANIMAL.search(title)))
    if official and not relevant:
        relevant = bool(_LIVESTOCK_TITLE.search(title))
    if not relevant or (_EXCLUDE.search(title) and not _DISEASE.search(title)):
        return None
    districts = sorted(set(_DISTRICT_RE.findall(text)))
    if not official and not districts and not re.search(r"\bUganda\b|\bUgandan\b|\bMAAIF\b", text):
        return None
    default = "livestock" if official and not _DISEASE.search(title) and not _CONTROL.search(title) else "advisory"
    category = next((name for name, rx in _CATEGORY if rx.search(title)), default)
    return {"category": category, "districts": districts}


def _clean_title(title: str, publisher: str) -> Tuple[str, str]:
    # Google News titles end with " - Publisher".
    m = re.match(r"^(.*\S)\s+-\s+([^-]{2,60})$", title)
    if m and (not publisher or m.group(2).strip() == publisher):
        return m.group(1), m.group(2).strip()
    return title, publisher


_TRUSTED_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in TRUSTED_PUBLISHERS) + r")\b", re.I)


def _trusted(publisher: str) -> bool:
    return bool(_TRUSTED_RE.search(publisher or ""))


_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "as", "over", "after", "with", "from", "at", "by", "uganda", "ugandan", "is", "its"}


def _words(title: str) -> set:
    t = re.sub(r"foot[- ]and[- ]mouth(?: disease)?", "fmd", title.lower())
    return {w for w in re.findall(r"[a-z0-9]+", t) if w not in _STOP and len(w) > 2}


def _same_story(a: set, b: set) -> bool:
    return bool(a and b) and len(a & b) / len(a | b) >= 0.5


def build_notices(feeds: Dict[str, str], now: Optional[dt.datetime] = None, stats: Optional[dict] = None) -> List[dict]:
    """feeds: {source_id: xml_text}. Returns filtered, de-duplicated notices, newest first.
    If stats is a dict, it is filled per source with how many items were kept and why others were dropped."""
    stats = {} if stats is None else stats
    def count(sid: str, why: str, publisher: str = "") -> None:
        st = stats.setdefault(sid, {"kept": 0, "too_old": 0, "undated": 0, "untrusted_publisher": 0, "not_animal_health": 0, "duplicate": 0, "untrusted_names": [], "newest_seen": None})
        st[why] = st.get(why, 0) + 1
        if why == "untrusted_publisher" and publisher and publisher not in st["untrusted_names"] and len(st["untrusted_names"]) < 15:
            st["untrusted_names"].append(publisher)
    now = now or dt.datetime.now(dt.timezone.utc)
    src = {s["id"]: s for s in SOURCES}
    seen, out, stories = set(), [], []
    rank = {"official": 0, "news": 1}
    items = []
    for sid, xml_text in feeds.items():
        meta = src.get(sid, {"id": sid, "name": sid, "kind": "news"})
        items += [(sid, meta, it) for it in parse_feed(xml_text)]
    # Official items first, then newest first, so a duplicate keeps the official or most recent version.
    epoch = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    items.sort(key=lambda x: (rank.get(x[1]["kind"], 1), -(x[2]["published"] or epoch).timestamp()))
    for sid, meta, it in items:
        if not it["title"] or not it["link"].startswith("http"):
            continue
        pub = it["published"]
        if pub is not None:
            st = stats.setdefault(sid, {"kept": 0, "too_old": 0, "undated": 0, "untrusted_publisher": 0, "not_animal_health": 0, "duplicate": 0, "untrusted_names": [], "newest_seen": None})
            iso = pub.astimezone(dt.timezone.utc).strftime("%Y-%m-%d")
            if not st["newest_seen"] or iso > st["newest_seen"]:
                st["newest_seen"] = iso
        official = meta["kind"] == "official"
        if pub is None:
            count(sid, "undated"); continue
        if pub > now + dt.timedelta(days=1) or (not official and (now - pub).days > MAX_AGE_DAYS):
            count(sid, "too_old"); continue
        if official and sum(1 for n in out if n["source_kind"] == "official" and n.get("body") == meta.get("body")) >= MAX_OFFICIAL:
            count(sid, "older_than_latest"); continue
        title, publisher = _clean_title(it["title"], it["publisher"])
        if sid.startswith("gnews") and not _trusted(publisher):
            count(sid, "untrusted_publisher", publisher); continue
        c = classify(title, it["summary"] if official else "", official=official)
        if c is None:
            count(sid, "not_animal_health"); continue
        key, words = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip(), _words(title)
        # Same story: very similar headline, or the same district(s) and kind of notice within 3 days.
        # The ministry's own posts are only merged when the title is identical.
        twin = not official and any(_same_story(words, w) or (c["districts"] and c["districts"] == d and c["category"] == cat and abs((pub - p).days) <= 3)
                                    for w, d, cat, p in stories)
        if key in seen or twin:
            count(sid, "duplicate"); continue
        seen.add(key); stories.append((words, c["districts"], c["category"], pub)); count(sid, "kept")
        out.append({
            "id": hashlib.sha1(it["link"].encode()).hexdigest()[:12],
            "title": title,
            "url": it["link"],
            "published": pub.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
            "source": meta["name"],
            "source_kind": meta["kind"],
            "publisher": meta.get("body") if official else (publisher or meta["name"]),
            **({"body": meta.get("body")} if official else {}),
            "category": c["category"],
            "districts": c["districts"],
        })
    official_items = sorted((n for n in out if n["source_kind"] == "official"), key=lambda n: n["published"], reverse=True)
    news = sorted((n for n in out if n["source_kind"] != "official"), key=lambda n: n["published"], reverse=True)[:MAX_ITEMS]
    return sorted(official_items + news, key=lambda n: n["published"], reverse=True)


_HEADERS = [
    {"User-Agent": _UA, "Accept": "application/rss+xml, application/xml, text/xml, */*"},
    # Some servers refuse the request above (HTTP 406 or 415); the second try asks plainly, still naming the job.
    {"User-Agent": "Mozilla/5.0 (compatible; " + _UA + ")", "Accept": "*/*"},
]


def fetch(url: str, timeout: int = 45, attempts: int = 2, opener=urllib.request.urlopen) -> str:
    """Fetch a feed, trying once more after a pause if the site is slow or fails (with plainer
    headers if it refused the first request's headers)."""
    headers = _HEADERS[0]
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers=headers)
            with opener(req, timeout=timeout) as r:
                return r.read().decode(r.headers.get_content_charset() or "utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 403, 404, 406, 415) and headers is _HEADERS[0]:
                headers = _HEADERS[1]
                if attempt == attempts - 1:
                    attempts += 1      # one extra try with the plainer headers
                continue
            if attempt == attempts - 1:
                raise
            time.sleep(5)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5)
    raise RuntimeError("unreachable")


def _carry_forward_official(notices: List[dict], previous: Optional[dict]) -> List[dict]:
    """Keep MAAIF livestock posts found on earlier runs, so a slow site can't make them disappear.

    Earlier posts are re-checked with today's rules; the newest MAX_OFFICIAL per body are kept."""
    old = []
    for n in (previous or {}).get("notices", []):
        c = classify(n.get("title", ""), official=True) if n.get("source_kind") == "official" else None
        if c is not None:
            old.append({**n, "category": c["category"], "body": n.get("body") or n.get("publisher") or "MAAIF"})
    official = [n for n in notices if n.get("source_kind") == "official"]
    have = {n["url"] for n in official} | {n["title"].lower() for n in official}
    official += [n for n in old if n["url"] not in have and n["title"].lower() not in have]
    by_body: Dict[str, List[dict]] = {}
    for n in sorted(official, key=lambda n: n["published"], reverse=True):
        by_body.setdefault(n.get("body") or n.get("publisher") or "MAAIF", []).append(n)
    official = [n for items in by_body.values() for n in items[:MAX_OFFICIAL]]
    news = [n for n in notices if n.get("source_kind") != "official"]
    return sorted(official + news, key=lambda n: n["published"], reverse=True)


def collect(sources: Iterable[dict] = SOURCES, fetcher=fetch, previous: Optional[dict] = None) -> dict:
    feeds, status = {}, []
    sources = list(sources)

    def one(s):
        try:
            xml_text = fetcher(s["url"])
            return s, xml_text, len(parse_feed(xml_text)), None
        except Exception as exc:  # network, HTTP or XML error: report it and carry on
            return s, None, 0, f"{type(exc).__name__}: {exc}"[:200]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, sources))       # keeps the order of SOURCES
    for s, xml_text, n, err in results:
        if err is None:
            feeds[s["id"]] = xml_text
            status.append({"id": s["id"], "name": s["name"], "url": s["url"], "ok": True, "items_read": n})
        else:
            status.append({"id": s["id"], "name": s["name"], "url": s["url"], "ok": False, "error": err})
    stats: dict = {}
    notices = build_notices(feeds, stats=stats)
    notices = _carry_forward_official(notices, previous)
    for st in status:
        if st["ok"]:
            st.update(stats.get(st["id"], {}))
    kept_previous = False
    if not feeds and previous and previous.get("notices"):
        notices, kept_previous = previous["notices"], True
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "note": "Titles, dates and links exactly as published by each source. Always open the source and follow your District Veterinary Officer.",
        "kept_previous": kept_previous,
        "sources": status,
        "notices": notices,
    }


def for_district(data: dict, district: Optional[str]) -> dict:
    """Notices with those naming the user's district first."""
    d = (district or "").strip().lower().replace(" district", "")
    items = data.get("notices", [])
    mine = [n for n in items if d and d in [x.lower() for x in n.get("districts", [])]]
    rest = [n for n in items if n not in mine]
    return {**{k: v for k, v in data.items() if k != "notices"}, "district": district, "in_your_district": mine, "other_notices": rest}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="notices.json")
    a = ap.parse_args(argv)
    try:
        with open(a.out, encoding="utf-8") as f:
            previous = json.load(f)
    except (OSError, ValueError):
        previous = None
    data = collect(previous=previous)
    sig = lambda d: json.dumps([d.get("notices"), [(x["id"], x["ok"]) for x in d.get("sources", [])]], sort_keys=True)  # counts alone don't trigger a commit
    if previous and sig(previous) == sig(data):
        print("unchanged: notices and source status are the same as last time")
        return 0
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    ok = sum(s["ok"] for s in data["sources"])
    print(f"{len(data['notices'])} notices from {ok}/{len(data['sources'])} sources" + (" (kept previous)" if data["kept_previous"] else ""))
    for s in data["sources"]:
        print(f"  {'ok ' if s['ok'] else 'ERR'} {s['name']}: " + (f"read {s['items_read']}, kept {s.get('kept', 0)}, untrusted {s.get('untrusted_publisher', 0)} {s.get('untrusted_names', [])}, not animal health {s.get('not_animal_health', 0)}, duplicate {s.get('duplicate', 0)}, old {s.get('too_old', 0)}, undated {s.get('undated', 0)}, newest {s.get('newest_seen')}" if s['ok'] else s['error']))
    return 0


if __name__ == "__main__":
    sys.exit(main())
