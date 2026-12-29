"""Builds the report page: collects runs, configs and module specs into one JSON blob and inlines it, the hand-written
Ideas tab (`docs/report/ideas.html`), the stylesheets and the scripts of `docs/report/src/` into a single HTML file
(opens offline; videos, images and sprites sit next to it: no data URIs, which keep a shared artifact from being opened
outside the organization)."""

import ast
import json
import shutil
from datetime import date
from pathlib import Path

from tacfind.report.configs import CONFIGS, REPO, config_sources
from tacfind.report.gso_physics import FOLDER as GSO67, physics_files, physics_section
from tacfind.report.gso_section import FOLDER as GSO, gso_files, gso_section
from tacfind.report.queue import QUEUE, queue_data
from tacfind.report.runs import collect_runs
from tacfind.report.specs import load_specs
from tacfind.report.sprites import sheet
from tacfind.report.versions import VERSIONS, collect_versions

SRC = REPO / "docs" / "report" / "src"
IDEAS = REPO / "docs" / "report" / "ideas.html"  # the Ideas tab: an HTML fragment written by hand
IDEA_FIGURES = REPO / "docs" / "figures" / "ideas"  # its figures, published as images/ideas/<file>
# In load order.
SCRIPTS = ("symbols.js", "compose.js", "charts.js", "diagram.js", "scene.js", "queue.js", "results.js", "arch.js",
           "selection.js", "gallery.js", "gso.js", "gso_edits.js", "gso_edit_ui.js", "gso_groups.js", "gso_set.js",
           "gso_phys.js", "gso_set_view.js", "objects_tab.js", "showcase.js", "evaluation.js", "failures.js",
           "perception.js", "tracedraw.js", "trace.js", "probe.js", "confuse.js", "story.js", "reports.js", "app.js")
STYLES = ("style.css", "queue.css", "ideas.css", "failures.css", "gso.css", "gso_groups.css", "gso_phys.css")
ROBOT_FRAME = "table_sanity_150.png"  # a rendered frame of our scene: arm, hand and objects on the table
ENV_VIDEO = "table_sanity.mp4"  # scripted explorer, no learning (environment check)
YCB_FILE = REPO / "tacfind" / "envs" / "ycb.py"
YCB_TABLES = {"v1": "OBJECTS", "v2": "OBJECTS_V2"}  # `ycb.SPLITS` by name: the source is parsed, not imported
MAX_FILES = 496  # files a build may hold in all: the published artifact takes at most 512 (16 kept spare)
GALLERY = "objects"  # runs/dev/objects/: written by tacfind/report/gallery.py (scripts/report.py --objects)
SPRITE_QUALITY = 80  # WebP quality of the object sprites (their cells were saved at 60 and 70)


def page_data(runs_dir: Path, configs: Path = CONFIGS) -> dict:
    """Everything the page shows. Video paths are relative to the page (`videos/dev/<file>`)."""
    sources = config_sources(configs)
    dev = runs_dir / "dev"
    frame = robot_frame(dev)
    gso = gso_section(dev / GSO)
    if gso:
        gso["physics"] = physics_section(dev / GSO67)
    return {
        "generated": date.today().isoformat(),
        "runs": collect_runs(runs_dir, sources), "config": sources, "specs": load_specs(),
        "envCheck": {"video": f"videos/dev/{ENV_VIDEO}"} if (dev / ENV_VIDEO).is_file() else None,
        "ycb": ycb_splits(), "gallery": object_gallery(dev / GALLERY), "gso": gso,
        "robotImage": f"images/{frame.name}" if frame else None,
    }


def ycb_objects(table: str = "OBJECTS", path: Path = YCB_FILE) -> dict:
    """{name: [mass kg, material, split]} of one YCB library table, read from the source of `tacfind.envs.ycb` without
    importing it (that would load the simulator)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == table for t in node.targets):
            return {k: list(v) for k, v in ast.literal_eval(node.value).items()}
    return {}


def ycb_splits() -> dict:
    """{split version: ycb_objects table} for `env.objects.split` (`ycb.SPLITS`)."""
    return {v: ycb_objects(table) for v, table in YCB_TABLES.items()}


def robot_frame(dev: Path) -> Path | None:
    """The rendered scene frame shown in the architecture diagram (None when none was rendered)."""
    return dev / ROBOT_FRAME if (dev / ROBOT_FRAME).is_file() else next(iter(sorted(dev.glob("table_sanity_*.png"))), None)


def object_gallery(cache: Path) -> dict | None:
    """The rendered object gallery (objects.json of `tacfind.report.gallery`), its splits taken from the latest split
    in the code (`ycb.OBJECTS_V2`), its images packed into one sprite per view (`cache`/sprites/<view>.webp, published
    as objects/<view>.webp) listed under `sprites` ({view: {"src", "cols", "rows", "w", "h"}}); each object's `images`
    and `grasp.images` are {view: cell index in that view's sprite}. None when it has not been rendered."""
    if not (cache / "objects.json").is_file():
        return None
    gallery, library = json.loads((cache / "objects.json").read_text()), ycb_objects(YCB_TABLES["v2"])
    cells: dict[str, list[Path]] = {}

    def place(name: str, views: list[str]) -> dict[str, int]:  # {view: cell} of the images that exist
        placed = {}
        for v in views:
            if (f := cache / f"{name}_{v}.webp").is_file():
                placed[v] = len(cells.setdefault(v, []))
                cells[v].append(f)
        return placed

    for obj in gallery["objects"]:
        obj["split"] = library[obj["name"]][2] if obj["name"] in library else None  # the current set, not the cache's
        obj["images"] = place(obj["name"], gallery["views"])
        if obj.get("grasp"):
            obj["grasp"]["images"] = place(obj["name"], obj["grasp"].get("views", []))
    gallery["sprites"] = {v: {"src": f"{GALLERY}/{v}.webp", **sheet(files, cache / "sprites" / f"{v}.webp",
                                                                    SPRITE_QUALITY)} for v, files in cells.items()}
    return gallery


def side_files(data: dict, runs_dir: Path) -> dict[str, Path]:
    """{published path: source file} of every video, image and sprite the page references."""
    dev = runs_dir / "dev"
    out = {f"images/ideas/{f.name}": f for f in sorted(IDEA_FIGURES.glob("*.webp"))}
    if data["envCheck"]:
        out[data["envCheck"]["video"]] = dev / ENV_VIDEO
    if data["robotImage"]:
        out[data["robotImage"]] = dev / Path(data["robotImage"]).name
    for view, sp in (data["gallery"] or {}).get("sprites", {}).items():
        out[sp["src"]] = dev / GALLERY / "sprites" / f"{view}.webp"
    gso = data.get("gso") or {}
    return out | gso_files(gso, dev / GSO) | physics_files(gso.get("physics"), dev / GSO67)


def render_html(data: dict, src: Path = SRC, ideas: Path = IDEAS) -> str:
    """The single-file page. The Ideas fragment goes in last, so no text in it is taken for a placeholder."""
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    scripts = "\n".join((src / name).read_text() for name in SCRIPTS)
    html, style = (src / "page.html").read_text(), "\n".join((src / n).read_text() for n in STYLES)
    for key, value in (("STYLE", style), ("DATA", blob), ("SCRIPTS", scripts), ("IDEAS", ideas.read_text())):
        html = html.replace(f"{{{{{key}}}}}", value, 1)
    return html


def build(runs_dir: Path, out_dir: Path, configs: Path = CONFIGS,
          versions: Path = VERSIONS, queue: Path = QUEUE, max_files: int = MAX_FILES) -> tuple[Path, dict, dict]:
    """Write out_dir/index.html and copy the side files next to it (videos/, images/, objects/ sprites, reports/ figures
    and videos of the run versions listed in `versions`, fetched into runs_dir/reports/). Refuses, before writing
    anything, a page with more than `max_files` files in all (the published artifact holds at most 512).

    Returns:
        (page path, page data, {published path: copied file}).
    """
    data = page_data(runs_dir, configs)
    data["queue"] = queue_data(versions, runs_dir / "reports", queue)
    data["reports"], report_files = collect_versions(versions, runs_dir / "reports")
    side = {rel: src for rel, src in {**side_files(data, runs_dir),
                                      **report_files}.items() if src.is_file()}
    if len(side) + 1 > max_files:
        raise SystemExit(f"report build refused: {len(side) + 1} files (page + side files) is more than {max_files}; "
                         "the published artifact holds at most 512. Use fewer side files (e.g. sprites, fewer clips).")
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("videos", "images", GALLERY, GSO, "reports"):
        if (out_dir / folder).is_dir():
            shutil.rmtree(out_dir / folder)
    copied = {}
    for rel, source in side.items():
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, out_dir / rel)
        copied[rel] = out_dir / rel
    page = out_dir / "index.html"
    page.write_text(render_html(data))
    total = sum(1 for f in out_dir.rglob("*") if f.is_file())
    print(f"report build: {total} files under {out_dir.name}/ (limit {max_files}; the artifact holds at most 512)")
    return page, data, copied
