"""Builds the report page: collects runs, configs and module specs into one JSON blob and inlines it, the stylesheet
and the scripts of `docs/report/src/` into a single HTML file (opens offline; videos sit next to it)."""

import ast
import base64
import json
import shutil
from datetime import date
from pathlib import Path

from tacfind.report.configs import CONFIGS, REPO, config_sources
from tacfind.report.runs import collect_runs, load_notes, planned
from tacfind.report.specs import load_specs
from tacfind.report.versions import VERSIONS, collect_versions

SRC = REPO / "docs" / "report" / "src"
SCRIPTS = ("symbols.js", "compose.js", "charts.js", "diagram.js", "scene.js", "results.js", "arch.js", "selection.js",
           "gallery.js", "showcase.js", "reports.js", "app.js")  # load order
ROBOT_FRAME = "table_sanity_150.png"  # a rendered frame of our scene: arm, hand and objects on the table
ENV_VIDEO = "table_sanity.mp4"  # scripted explorer, no learning (environment check)
YCB_FILE = REPO / "tacfind" / "envs" / "ycb.py"
MAX_FILES = 480  # files a build may hold in all: the published artifact takes at most 512
GALLERY = "objects"  # runs/dev/objects/: written by tacfind/report/gallery.py (scripts/report.py --objects)


def page_data(runs_dir: Path, notes_path: Path, configs: Path = CONFIGS) -> dict:
    """Everything the page shows. Video paths are relative to the page (`videos/<run>/<file>`)."""
    sources, notes = config_sources(configs), load_notes(notes_path)
    runs = collect_runs(runs_dir, sources, notes)
    dev = runs_dir / "dev"
    frame = dev / ROBOT_FRAME if (dev / ROBOT_FRAME).is_file() else next(iter(sorted(dev.glob("table_sanity_*.png"))), None)
    return {
        "generated": date.today().isoformat(),
        "runs": runs, "planned": planned(sources, runs, notes), "config": sources, "specs": load_specs(),
        "envCheck": {"video": f"videos/dev/{ENV_VIDEO}"} if (dev / ENV_VIDEO).is_file() else None,
        "ycb": ycb_objects(), "gallery": object_gallery(dev / GALLERY),
        "robotImage": f"data:image/png;base64,{base64.b64encode(frame.read_bytes()).decode()}" if frame else None,
    }


def ycb_objects(path: Path = YCB_FILE) -> dict:
    """{name: [mass kg, material, split]} of the YCB library, read from the source of `tacfind.envs.ycb` without
    importing it (that would load the simulator)."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "OBJECTS" for t in node.targets):
            return {k: list(v) for k, v in ast.literal_eval(node.value).items()}
    return {}


def object_gallery(cache: Path) -> dict | None:
    """The rendered object gallery (objects.json of `tacfind.report.gallery`), its splits taken from the current
    `ycb.OBJECTS`, with each object's images inlined as
    data URIs under `images` ({view: uri}) and its hold images as page-relative side files under `grasp.images`
    ({view: "objects/<file>"}, see `gallery_files`); None when it has not been rendered."""
    if not (cache / "objects.json").is_file():
        return None
    gallery, library = json.loads((cache / "objects.json").read_text()), ycb_objects()
    for obj in gallery["objects"]:
        obj["split"] = library[obj["name"]][2] if obj["name"] in library else None  # the current set, not the cache's
        files = {view: cache / f"{obj['name']}_{view}.webp" for view in gallery["views"]}
        obj["images"] = {view: f"data:image/webp;base64,{base64.b64encode(f.read_bytes()).decode()}"
                         for view, f in files.items() if f.is_file()}
        if obj.get("grasp"):
            obj["grasp"]["images"] = {v: f"{GALLERY}/{obj['name']}_{v}.webp" for v in obj["grasp"].get("views", [])
                                      if (cache / f"{obj['name']}_{v}.webp").is_file()}
    return gallery


def gallery_files(data: dict, runs_dir: Path) -> dict[str, Path]:
    """{published path: source file} of the gallery's side files (hold images)."""
    objects = data["gallery"]["objects"] if data["gallery"] else []
    return {rel: runs_dir / "dev" / rel for o in objects for rel in (o.get("grasp") or {}).get("images", {}).values()}


def videos_to_copy(data: dict, runs_dir: Path) -> dict[str, Path]:
    """{published path: source file} of every video the page references."""
    out = {f"videos/{r['id']}/{v['file']}": runs_dir / r["id"] / "videos" / v["file"] for r in data["runs"]
           for v in r["videos"]}
    if data["envCheck"]:
        out[data["envCheck"]["video"]] = runs_dir / "dev" / ENV_VIDEO
    return out


def render_html(data: dict, src: Path = SRC) -> str:
    """The single-file page."""
    blob = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    scripts = "\n".join((src / name).read_text() for name in SCRIPTS)
    html = (src / "page.html").read_text()
    for key, value in (("STYLE", (src / "style.css").read_text()), ("DATA", blob), ("SCRIPTS", scripts)):
        html = html.replace(f"{{{{{key}}}}}", value, 1)
    return html


def build(runs_dir: Path, out_dir: Path, notes_path: Path, configs: Path = CONFIGS,
          versions: Path = VERSIONS, max_files: int = MAX_FILES) -> tuple[Path, dict, dict]:
    """Write out_dir/index.html and copy the side files next to it (videos/, objects/ hold images, reports/ figures
    and videos of the run versions listed in `versions`, fetched into runs_dir/reports/). Refuses, before writing
    anything, a page with more than `max_files` files in all (the published artifact holds at most 512).

    Returns:
        (page path, page data, {published path: copied file}).
    """
    data = page_data(runs_dir, notes_path, configs)
    data["reports"], report_files = collect_versions(versions, runs_dir / "reports")
    side = {rel: src for rel, src in {**videos_to_copy(data, runs_dir), **gallery_files(data, runs_dir),
                                      **report_files}.items() if src.is_file()}
    if len(side) + 1 > max_files:
        raise SystemExit(f"report build refused: {len(side) + 1} files (page + side files) is more than {max_files}; "
                         "the published artifact holds at most 512. Use fewer side files (e.g. sprites, fewer clips).")
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in ("videos", GALLERY, "reports"):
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
