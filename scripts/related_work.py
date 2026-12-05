"""Render the literature survey (`runs/dev/related_work/papers.json`) as one self-contained "Related work" page.

Sits outside the training pipeline: a documentation step. The page is static HTML (everything readable without
script) plus a small inline filter script; it loads nothing from outside, so it can be published as an artifact.
Run: `python scripts/related_work.py [--src papers.json] [--out page/index.html]`.
"""

import argparse
import json
import re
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
button.rst{font:inherit;min-height:44px;padding:0 14px;background:none;color:inherit;border:1px solid var(--mut);border-radius:4px;cursor:pointer}
button.rst:hover{background:var(--soft)}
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
    elif "search result" in p["verified"] or "uncertain" in p["venue"]:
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
        cells = [link(p), authors(p), e(p["venue"]), e(first_sentence(p["summary"])), e(clean(p["relevance"]))]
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
        f'<ul class="tags" aria-label="Modalities, hand, sim or real">{tags}</ul>{caveats(p)}</article>'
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
        '<button id="reset" type="button" class="rst">Reset</button>'
        '<span id="cnt" class="count" role="status" aria-live="polite"></span></div>'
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
    venue = sum("snippet" not in p["verified"] and ("search result" in p["verified"] or "uncertain" in p["venue"])
                for p in papers)
    return (
        f"<p>Papers were found by literature search and each entry was checked against its arXiv abstract page or the "
        f"publisher's page on {e(d['generated'])}. Summaries paraphrase the abstracts; the relevance lines are this "
        f"project's reading. {len(papers) - snippet} of {len(papers)} entries were verified by opening the page, "
        f"{snippet} only from a search-result snippet (marked \"Unverified entry\"); {venue} further venues could "
        f"not be confirmed (marked \"Unverified venue\").</p>"
    )


def page(d: dict) -> str:
    """The whole HTML document."""
    papers, cats = d["papers"], d["categories"]
    gaps = "".join(f"<li>{e(g)}</li>" for g in d["gaps"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Related work</title><style>{CSS}</style></head><body>
<header class="band"><h1>Related work: finding a shape-specified target by touch</h1>
<p class="lead">{len(papers)} papers on tactile-only search, touch-to-shape matching, active exploration, dexterous RL
and their neighbours, checked on {e(d['generated'])}.</p>
<nav aria-label="Sections"><a href="#closest">Closest prior work</a><a href="#open">What is left open</a>
<a href="#papers">All papers</a><a href="#method">How this list was made</a></nav></header>
<main>
<section class="band" id="closest" aria-labelledby="h-closest"><h2 id="h-closest">Closest prior work</h2>
<p class="blurb">{sum(p['closest'] for p in papers)} systems that come nearest to this project: finding a target given
as a 3D shape among distractors, by touch alone, and pulling it out.</p>{closest_table([p for p in papers if p['closest']])}</section>
<section class="band" id="open" aria-labelledby="h-open"><h2 id="h-open">What the literature leaves open</h2>
<ul class="gaps">{gaps}</ul></section>
<section class="band" id="papers" aria-labelledby="h-papers"><h2 id="h-papers">All papers</h2>{all_papers(cats, papers)}</section>
<section class="band" id="method" aria-labelledby="h-method"><h2 id="h-method">How this list was made</h2>{method(d)}</section>
</main><script>{JS}</script></body></html>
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
