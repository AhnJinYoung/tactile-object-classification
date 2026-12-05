"""Render the literature survey (`runs/dev/related_work/papers.json`) as one self-contained "Related work" page.

Sits outside the training pipeline: a documentation step. The page is static HTML (everything readable without
script) plus a small inline filter script; it loads nothing from outside, so it can be published as an artifact.
Run: `python scripts/related_work.py [--src papers.json] [--out page/index.html]`.
"""

import argparse
import json
import re
import unicodedata
from html import escape
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "runs" / "dev" / "related_work"

CSS = """
/* VOICE work: a reference document, calm and dense
   IDEA a printed timetable of prior work: strict left edge, fine rules, one signal colour
   PICTURE the category tally, one bar per research line, doubling as the filter
   COLOUR white / near-black ground, black ink, signal red for closest work, one grey
   TYPE Archivo-style grotesque from local fonts only (no web fonts)
   LAYOUT one column up to 1240px; tables stack into labelled rows below 600px */
:root{color-scheme:light dark;--bg:light-dark(#fff,#0e0e0e);--ink:light-dark(#111,#ececec);--mut:light-dark(#5c5c5c,#a3a3a3);--rule:light-dark(#d9d9d9,#2e2e2e);--soft:light-dark(#f4f4f4,#1a1a1a);--red:light-dark(#c8001f,#ff5c73)}
:root[data-theme=light]{color-scheme:light}
:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:16px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Archivo,"Helvetica Neue",Arial,system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(24px,4vw,48px) max(5vw,16px);max-width:1240px;margin:0 auto}
header.band{border-top:8px solid var(--ink)}
h1{font-size:clamp(32px,5vw,48px);line-height:1.05;letter-spacing:-.02em;margin:0 0 12px;text-wrap:balance;max-width:22ch}
h2{font-size:26px;line-height:1.15;letter-spacing:-.01em;margin:0 0 6px;padding-top:14px;border-top:2px solid var(--ink)}
h3{font-size:19px;margin:28px 0 2px}
p{max-width:70ch}
.lead{font-size:17px;color:var(--mut);margin:0}
a{color:inherit;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:3px}
a:hover{color:var(--red)}
:focus-visible{outline:3px solid var(--red);outline-offset:2px}
nav{display:flex;flex-wrap:wrap;gap:4px 20px;margin-top:18px;font-size:15px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{text-align:start;vertical-align:top;padding:10px 12px 10px 0;border-bottom:1px solid var(--rule)}
thead th{font-size:13px;color:var(--mut);font-weight:600;border-bottom:2px solid var(--ink)}
.nw{white-space:nowrap}
ul.gaps{padding-left:1.2em;max-width:80ch}
ul.gaps li{margin:6px 0}
.ctl{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin:16px 0}
input[type=search]{font:inherit;font-size:16px;padding:10px 12px;min-height:44px;width:min(100%,26em);border:1px solid var(--mut);border-radius:4px;background:var(--bg);color:var(--ink)}
label.tog{display:inline-flex;gap:8px;align-items:center;min-height:44px;cursor:pointer}
button.btn{font:inherit;min-height:44px;padding:0 14px;background:none;color:inherit;border:1px solid var(--mut);border-radius:4px;cursor:pointer}
button.btn:hover{background:var(--soft)}
label.tog input{width:20px;height:20px;accent-color:var(--red)}
.count{font-weight:600;font-variant-numeric:tabular-nums}
.tally{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:6px 24px;margin:8px 0 4px}
.tally button{all:unset;box-sizing:border-box;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 10px;min-height:44px;padding:6px 8px;border-radius:4px;cursor:pointer}
.tally button:hover{background:var(--soft)}
.tally button:focus-visible{outline:3px solid var(--red)}
.tally button[aria-pressed=true]{background:var(--soft);box-shadow:inset 3px 0 0 var(--ink)}
.tally .n{font-variant-numeric:tabular-nums;font-weight:700}
.bar{grid-column:1/-1;height:6px;background:var(--rule)}
.bar i{display:block;height:100%;background:var(--ink)}
.bar b{display:block;height:100%;background:var(--red);margin-top:-6px}
.key{font-size:14px;color:var(--mut)}
.key i{display:inline-block;width:14px;height:6px;vertical-align:middle;margin:0 4px 0 10px}
.blurb{color:var(--mut);margin:0 0 6px}
article{padding:14px 0;border-bottom:1px solid var(--rule)}
article h4{font-size:17px;line-height:1.3;margin:0 0 2px}
.meta{color:var(--mut);font-size:15px;margin:0 0 6px}
article p{margin:4px 0}
.rel{font-size:15px}
.tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;padding:0;list-style:none}
.tags li{font-size:13px;padding:2px 8px;border:1px solid var(--rule);border-radius:3px}
.mark{display:inline-block;font-size:13px;font-weight:700;color:var(--red);border:1px solid currentColor;border-radius:3px;padding:0 6px;margin-left:6px;vertical-align:2px}
.warn{font-size:13px;color:var(--mut);font-style:italic}
.cite{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:10px}
.ref{flex:1 1 28em;font:13.5px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--soft);padding:8px 10px;border-radius:3px;overflow-wrap:anywhere;user-select:all}
td .cite .ref{flex-basis:18em}
.manual{display:grid;gap:8px;margin:0 0 16px;max-width:60em}
.manual textarea{font:13px/1.4 ui-monospace,Menlo,Consolas,monospace;padding:8px;background:var(--bg);color:var(--ink);border:1px solid var(--mut);border-radius:4px;width:100%}
.manual button{justify-self:start}
#live{position:fixed;left:50%;bottom:16px;transform:translateX(-50%);max-width:calc(100% - 32px);background:var(--ink);color:var(--bg);padding:10px 16px;border-radius:4px;font-size:15px;z-index:9}
#live:empty{display:none}
.empty{color:var(--mut);padding:16px 0}
[hidden]{display:none!important}
@media(max-width:600px){table{font-size:14px}.stack thead{display:none}.stack tr{display:grid;padding-block:10px;border-bottom:1px solid var(--rule)}.stack td{display:block;border:0;padding:3px 0}.stack td::before{content:attr(data-l);display:block;font-size:13px;color:var(--mut)}}
"""

JS = """{
const q=document.getElementById('q'),only=document.getElementById('only'),cnt=document.getElementById('cnt');
const btns=[...document.querySelectorAll('.tally button')],cards=[...document.querySelectorAll('article[data-cat]')];
const groups=[...document.querySelectorAll('section.cat')],none=document.getElementById('none');
const cats=new Set();
const apply=()=>{
  const terms=q.value.toLowerCase().split(/\\s+/).filter(Boolean);let n=0;
  for(const c of cards){
    const ok=(!cats.size||cats.has(c.dataset.cat))&&(!only.checked||c.dataset.closest==='1')&&terms.every(t=>c.dataset.q.includes(t));
    c.hidden=!ok;if(ok)n++;
  }
  for(const g of groups)g.hidden=!g.querySelector('article:not([hidden])');
  cnt.textContent=n===1?'1 paper shown':n+' papers shown';none.hidden=n>0;
};
for(const b of btns)b.addEventListener('click',()=>{
  const id=b.dataset.cat;cats.has(id)?cats.delete(id):cats.add(id);
  b.setAttribute('aria-pressed',cats.has(id));apply();
});
document.getElementById('reset').addEventListener('click',()=>{q.value='';only.checked=false;cats.clear();for(const b of btns)b.setAttribute('aria-pressed','false');apply();});
q.addEventListener('input',apply);only.addEventListener('change',apply);apply();
}"""


JS_COPY = """{
const live=document.getElementById('live'),manual=document.getElementById('manual'),mt=document.getElementById('mt');
let tid=0;
const say=m=>{clearTimeout(tid);live.textContent=m;tid=setTimeout(()=>{live.textContent=''},4000);};
const legacy=t=>{
  const a=document.createElement('textarea');a.value=t;a.setAttribute('readonly','');
  a.style.cssText='position:fixed;top:0;left:0;opacity:0';document.body.appendChild(a);a.select();
  let ok=false;try{ok=document.execCommand('copy');}catch(_){}a.remove();return ok;
};
const copy=async(t,msg,sel,btn)=>{
  let ok=false;
  try{await navigator.clipboard.writeText(t);ok=true;}catch(_){ok=legacy(t);}
  if(ok){
    say(msg);
    if(btn){const o=btn.textContent;btn.textContent='Copied';setTimeout(()=>{btn.textContent=o;},1500);}
    return;
  }
  if(sel){const r=document.createRange();r.selectNodeContents(sel);const s=getSelection();s.removeAllRanges();s.addRange(r);}
  else{mt.value=t;manual.hidden=false;mt.focus();mt.select();}
  say('Copying was blocked here. The text is selected: press Ctrl+C (Cmd+C on a Mac).');
};
document.addEventListener('click',ev=>{
  const b=ev.target.closest('button[data-copy]');if(!b)return;
  const c=b.closest('.cite'),r=c.querySelector('.ref');
  if(b.dataset.copy==='ref')copy(r.textContent,'Reference copied',r,b);else copy(c.dataset.bib,'BibTeX copied',null,b);
});
const shown=()=>[...document.querySelectorAll('article[data-cat]:not([hidden]) .cite')];
const bulk=(f,what)=>{
  const cs=shown();if(!cs.length){say('No papers shown');return;}
  copy(f(cs),'Copied '+cs.length+' '+what,null,null);
};
document.getElementById('allref').addEventListener('click',()=>bulk(cs=>cs.map((c,i)=>'['+(i+1)+'] '+c.querySelector('.ref').textContent).join('\\n'),'references'));
document.getElementById('allbib').addEventListener('click',()=>bulk(cs=>cs.map(c=>c.dataset.bib).join('\\n\\n'),'BibTeX entries'));
document.getElementById('mclose').addEventListener('click',()=>{manual.hidden=true;});
}"""

JOURNALS = ("IEEE RA-L", "IEEE T-RO", "IJRR", "Science Robotics", "Sensors", "Robotics and Autonomous Systems",
            "Cognitive Psychology", "Frontiers", "Autonomous Robots")
STOP = {"a", "an", "the", "on", "of", "for", "to", "in", "and", "with", "from", "via", "by", "at", "towards"}


def venue_parts(p: dict) -> dict:
    """Venue without verification notes, split into kind, name, volume/number/pages, year and arXiv id."""
    v = re.sub(r"\s+\((?!\d{4}\))[^)]*\)", "", p["venue"]).strip()  # keep only a bare "(2018)"
    if v.startswith("arXiv preprint"):
        aid = re.search(r"arxiv\.org/abs/([\w.]+)", p["url"])
        return {"kind": "misc", "name": "arXiv preprint", "year": str(p["year"]), "arxiv": aid[1] if aid else ""}
    m = re.fullmatch(r"(.+?) (\d+)(?:\((\d+)\))?(?::(\d+))? \((\d{4})\)", v)  # journal: "Name 17(12):2762 (2017)"
    if m:
        return {"kind": "article", "name": m[1], "vol": m[2], "no": m[3], "pages": m[4], "year": m[5], "inline": False}
    y = re.findall(r"\b(?:19|20)\d\d\b", v)
    kind = "article" if v.startswith(JOURNALS) else "inproceedings"
    return {"kind": kind, "name": v, "year": y[-1] if y else str(p["year"]), "inline": bool(y)}


def names(p: dict) -> list[str]:
    """Author names given in the survey (at most the first three)."""
    return [a.strip() for a in p["authors"].replace(" et al.", "").split(",") if a.strip()]


def reference(p: dict) -> str:
    """Short IEEE-like reference: `First Author et al., "Title," Venue Year.`"""
    ns, n = names(p), p["n_authors"]
    who = ns[0] if n == 1 else f"{ns[0]} and {ns[1]}" if n == 2 else f"{ns[0]} et al."
    title = f'"{p["title"]}"' if p["title"][-1] in "?!" else f'"{p["title"]},"'
    v = venue_parts(p)
    if v["kind"] == "misc":
        venue = f"arXiv preprint arXiv:{v['arxiv']}, {v['year']}" if v["arxiv"] else f"arXiv preprint, {v['year']}"
    elif "vol" in v:
        extra = (f", no. {v['no']}" if v["no"] else "") + (f", Art. no. {v['pages']}" if v["pages"] else "")
        venue = f"{v['name']}, vol. {v['vol']}{extra}, {v['year']}"
    else:
        venue = v["name"] if v["inline"] else f"{v['name']}, {v['year']}"
    return f"{who}, {title} {venue}".rstrip(".") + "."


def bib_key(p: dict, seen: set[str]) -> str:
    """Key like `higuera2024sparsh`: first author's surname, year, first content word of the title; unique."""
    sur = unicodedata.normalize("NFKD", names(p)[0].split()[-1]).encode("ascii", "ignore").decode().lower()
    word = next((w for w in re.findall(r"[A-Za-z0-9]+", p["title"]) if w.lower() not in STOP), "x").lower()
    key = base = f"{re.sub(r'[^a-z]', '', sur)}{venue_parts(p)['year']}{word}"
    for suffix in "bcdefgh":
        if key not in seen:
            break
        key = base + suffix
    seen.add(key)
    return key


def bibtex(p: dict, key: str) -> str:
    """Minimal BibTeX entry; truncated author lists end in "and others"."""
    ns, v = names(p), venue_parts(p)
    tex = lambda s: re.sub(r"([&%#_$])", r"\\\1", s)  # noqa: E731
    who = " and ".join(ns) + (" and others" if p["n_authors"] > len(ns) else "")
    f = {"author": who, "title": tex(p["title"]), "year": v["year"]}
    if v["kind"] == "misc":
        f |= {"eprint": v["arxiv"], "archivePrefix": "arXiv"} if v["arxiv"] else {"howpublished": "Preprint"}
    else:
        name = re.sub(r"\s+", " ", re.sub(r"\b(?:19|20)\d\d\b", "", v["name"])).strip(" ,")
        f["journal" if v["kind"] == "article" else "booktitle"] = tex(name)
        f |= {k: v[k] for k in ("vol", "no", "pages") if v.get(k)}
        f = {{"vol": "volume", "no": "number"}.get(k, k): x for k, x in f.items()}
    f["url"] = p["url"]
    return f"@{v['kind']}{{{key},\n" + ",\n".join(f"  {k} = {{{x}}}" for k, x in f.items()) + "\n}"


def cite(p: dict) -> str:
    """Reference text with Copy and BibTeX buttons; the BibTeX entry rides in a data attribute."""
    return (
        f'<div class="cite" data-bib="{e(p["_bib"])}"><code class="ref">{e(p["_ref"])}</code>'
        f'<button type="button" class="btn" data-copy="ref" aria-label="Copy reference">Copy</button>'
        f'<button type="button" class="btn" data-copy="bib" aria-label="Copy BibTeX entry">BibTeX</button></div>'
    )


def venue_unsure(p: dict) -> bool:
    """True when the venue is marked unconfirmed in the survey."""
    v = p["venue"]
    return "search result" in p["verified"] or "uncertain" in v or "not confirmed" in v


def e(text: object) -> str:
    """Escape any JSON value for HTML text or a double-quoted attribute."""
    return escape(str(text), quote=True)


def clean(text: str) -> str:
    """Drop the project-name remark and speak of "this project" rather than "the project"."""
    text = re.sub(r"\s*\([^()]*TacFind[^()]*\)", "", text)
    return re.sub(r"\b([Tt])he project\b", lambda m: ("T" if m[1] == "T" else "t") + "his project", text)


def link(p: dict) -> str:
    """Title linked to the paper page, opened in a new tab."""
    return f'<a href="{e(p["url"])}" target="_blank" rel="noopener noreferrer">{e(p["title"])}</a>'


def caveats(p: dict) -> str:
    """Notes for entries checked only from a search snippet, and for venues that are not confirmed."""
    notes = []
    if "snippet" in p["verified"]:
        notes.append(f"Unverified entry: {p['verified']}.")
    elif venue_unsure(p):
        notes.append("Unverified venue.")
    return "".join(f'<p class="warn">{e(n)}</p>' for n in notes)


def authors(p: dict) -> str:
    """Author line; the total count is added when the list is truncated."""
    extra = f" ({p['n_authors']} authors)" if "et al" in p["authors"] else ""
    return e(p["authors"] + extra)


def first_sentence(text: str) -> str:
    """First sentence of a summary, for the one-line "what it does" column."""
    return re.split(r"(?<!e\.g)(?<!i\.e)\.\s", text, maxsplit=1)[0].rstrip(".") + "."


def closest_table(papers: list[dict]) -> str:
    """Compact table of the papers marked closest."""
    heads = ["Paper", "Authors", "Venue", "What it does", "How this project differs"]
    rows = []
    for p in papers:
        cells = [link(p) + cite(p), authors(p), e(p["venue"]), e(first_sentence(p["summary"])), e(clean(p["relevance"]))]
        tds = "".join(f'<td data-l="{h}">{c}</td>' for h, c in zip(heads, cells))
        rows.append(f"<tr>{tds}</tr>")
    th = "".join(f'<th scope="col">{h}</th>' for h in heads)
    return f'<div class="scroll"><table class="stack"><thead><tr>{th}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def card(p: dict) -> str:
    """One paper: linked title, authors, venue, summary, relevance, tags and caveats."""
    query = e(" ".join([p["title"], p["authors"], p["summary"]]).lower())
    mark = '<span class="mark">Closest</span>' if p["closest"] else ""
    tags = [p["modalities"], p["hand"], p["sim_or_real"]]
    tags = "".join(f"<li>{e(t)}</li>" for t in tags if t and not t.startswith("n/a"))
    return (
        f'<article data-cat="{e(p["category"])}" data-closest="{int(p["closest"])}" data-q="{query}">'
        f"<h4>{link(p)}{mark}</h4>"
        f'<p class="meta">{authors(p)}. <span class="nw">{e(p["venue"])}</span>, {e(p["year"])}.</p>'
        f'<p>{e(p["summary"])}</p><p class="rel"><strong>Relevance:</strong> {e(clean(p["relevance"]))}</p>'
        f'<ul class="tags" aria-label="Modalities, hand, sim or real">{tags}</ul>{caveats(p)}{cite(p)}</article>'
    )


def tally(cats: list[dict], papers: list[dict]) -> str:
    """Category bars (all papers in ink, closest in red) that double as filter toggles."""
    top = max(sum(p["category"] == c["id"] for p in papers) for c in cats)
    out = []
    for c in cats:
        n = sum(p["category"] == c["id"] for p in papers)
        k = sum(p["category"] == c["id"] and p["closest"] for p in papers)
        out.append(
            f'<button type="button" data-cat="{e(c["id"])}" aria-pressed="false">'
            f'<span>{e(c["title"])}</span><span class="n">{n}</span>'
            f'<span class="bar" aria-hidden="true"><i style="width:{100 * n / top:.1f}%"></i>'
            f'<b style="width:{100 * k / top:.1f}%"></b></span></button>'
        )
    return f'<div class="tally" role="group" aria-label="Filter by category">{"".join(out)}</div>'


def all_papers(cats: list[dict], papers: list[dict]) -> str:
    """Filter controls followed by the papers grouped by category, in survey order."""
    groups = []
    for c in cats:
        items = "".join(card(p) for p in papers if p["category"] == c["id"])
        groups.append(
            f'<section class="cat" aria-labelledby="c-{e(c["id"])}"><h3 id="c-{e(c["id"])}">{e(c["title"])}</h3>'
            f'<p class="blurb">{e(c["blurb"])}</p>{items}</section>'
        )
    controls = (
        '<div class="ctl"><label for="q" class="key">Filter</label>'
        '<input id="q" type="search" placeholder="Title, author or summary words" autocomplete="off">'
        '<label class="tog" for="only"><input id="only" type="checkbox"> Closest only</label>'
        '<button id="reset" type="button" class="btn">Reset</button>'
        '<span id="cnt" class="count" role="status" aria-live="polite"></span>'
        '<button id="allref" type="button" class="btn">Copy all visible references</button>'
        '<button id="allbib" type="button" class="btn">Copy visible as BibTeX</button></div>'
        '<div id="manual" class="manual" hidden><label for="mt">Copying was blocked: the text below is selected, '
        'press Ctrl+C (Cmd+C on a Mac).</label><textarea id="mt" readonly rows="8"></textarea>'
        '<button id="mclose" type="button" class="btn">Close</button></div>'
    )
    key = (
        '<p class="key">Bars: papers per category<i style="background:var(--ink)"></i>all'
        '<i style="background:var(--red)"></i>closest. Click to filter (several may be combined).</p>'
    )
    return (
        f"{tally(cats, papers)}{key}{controls}{''.join(groups)}"
        '<p id="none" class="empty" hidden>No paper matches these filters.</p>'
    )


def method(d: dict) -> str:
    """How the list was made, with counts derived from the `verified` field."""
    papers = d["papers"]
    snippet = sum("snippet" in p["verified"] for p in papers)
    venue = sum("snippet" not in p["verified"] and venue_unsure(p) for p in papers)
    return (
        f"<p>Papers were found by literature search and each entry was checked against its arXiv abstract page or the "
        f"publisher's page on {e(d['generated'])}. Summaries paraphrase the abstracts; the relevance lines are this "
        f"project's reading. {len(papers) - snippet} of {len(papers)} entries were verified by opening the page, "
        f"{snippet} only from a search-result snippet (marked \"Unverified entry\"); {venue} further venues could "
        f"not be confirmed (marked \"Unverified venue\").</p>"
    )


def page(d: dict) -> str:
    """The whole HTML document."""
    seen: set[str] = set()
    papers = [{**p, "_ref": reference(p), "_bib": bibtex(p, bib_key(p, seen))} for p in d["papers"]]
    cats = d["categories"]
    gaps = "".join(f"<li>{e(g)}</li>" for g in d["gaps"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Related work</title><style>{CSS}</style></head><body>
<header class="band"><h1>Related work: finding a shape-specified target by touch</h1>
<p class="lead">{len(papers)} papers on tactile-only search, touch-to-shape matching, active exploration, dexterous RL
and their neighbours, checked on {e(d['generated'])}.</p>
<p class="lead">References use a short IEEE-like form, <code>First Author et al., "Title," Venue Year.</code>
(preprints: <code>arXiv preprint arXiv:ID, Year</code>); BibTeX entries list the authors given here, then "others".</p>
<nav aria-label="Sections"><a href="#closest">Closest prior work</a><a href="#open">What is left open</a>
<a href="#papers">All papers</a><a href="#method">How this list was made</a></nav></header>
<main>
<section class="band" id="closest" aria-labelledby="h-closest"><h2 id="h-closest">Closest prior work</h2>
<p class="blurb">{sum(p['closest'] for p in papers)} systems that come nearest to this project: finding a target given
as a 3D shape among distractors, by touch alone, and pulling it out.</p>
{closest_table([p for p in papers if p['closest']])}</section>
<section class="band" id="open" aria-labelledby="h-open"><h2 id="h-open">What the literature leaves open</h2>
<ul class="gaps">{gaps}</ul></section>
<section class="band" id="papers" aria-labelledby="h-papers"><h2 id="h-papers">All papers</h2>
{all_papers(cats, papers)}</section>
<section class="band" id="method" aria-labelledby="h-method"><h2 id="h-method">How this list was made</h2>
{method(d)}</section>
</main><div id="live" role="status" aria-live="polite"></div>
<script>{JS}</script><script>{JS_COPY}</script></body></html>
"""


def main() -> None:
    """Read the survey JSON and write the page."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=DIR / "papers.json")
    ap.add_argument("--out", type=Path, default=DIR / "page" / "index.html")
    args = ap.parse_args()
    data = json.loads(args.src.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page(data))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KiB, {len(data['papers'])} papers)")


if __name__ == "__main__":
    main()
