"""Writes the user's hand corrections of the GSO object types, made on the report page (Objects tab, "GSO objects by
type and shape"; `docs/report/src/gso_edits.js`), into `docs/report/gso_types.yaml`, which `gso_types.py` reads at the
next page build. The edits come as the page's JSON ("Copy my changes" / "Download my changes", or the artifact's
database document `gso_edits/current`):

    {"kind": "tacseek-gso-type-edits", "version": 1,
     "moves": {object name: type, or null = taken out and not placed yet (left as it is)},
     "new_types": {type: family}, "picks": {type: object name}, "dropped": [type]}

    python -m tacfind.report.gso_type_edits edits.json [--types docs/report/gso_types.yaml]

The object lines are changed in place (the rest of the file keeps its order and comments); the families block is
rewritten with new types appended to their family (not soft); `picks` and `dropped` sections are written before
`objects:` (replacing earlier ones).
"""

import argparse
import json
import re
from pathlib import Path

import yaml

from tacfind.report.gso_types import TYPES_FILE, load_choices, load_types

KIND = "tacseek-gso-type-edits"
CHOICES_NOTE = ("# picks: the dataset object the user chose for a type (overrules the rule of gso_types.py);\n"
                "# dropped: types with no object in the dataset. Written by tacfind/report/gso_type_edits.py.\n")


def scalar(value: str) -> str:
    """A YAML scalar as one line (quoted only where YAML needs it)."""
    return yaml.safe_dump(value, width=10**9).removesuffix("\n").removesuffix("\n...")


def apply_edits(edits: dict, path: Path = TYPES_FILE) -> dict:
    """Rewrites the types file with the edits (see the module docstring).

    Args:
        edits: the page's edits JSON, parsed. path: the types file.

    Returns:
        {moved: count, unplaced: [object names taken out but not placed: unchanged], new_types: [type],
        picks: {type: name}, dropped: [type]}. Raises ValueError on an unknown object, type or family, or a pick
        that is not a member of its type after the moves.
    """
    if edits.get("kind") != KIND:
        raise ValueError(f"not an edits file of the report page (kind {edits.get('kind')!r})")
    labels, types = load_types(path)
    families: dict[str, dict[str, dict]] = {}
    for t, info in types.items():
        families.setdefault(info["family"], {})[t] = {"soft": info["soft"]}
    for t, family in edits.get("new_types", {}).items():
        if t in types or family not in families or not t.strip():
            raise ValueError(f"new type {t!r}: exists already, or its family {family!r} is unknown")
        families[family][t] = {"soft": False}
    known = {t for members in families.values() for t in members}
    moves = {n: t for n, t in edits.get("moves", {}).items() if t is not None}
    unplaced = sorted(n for n, t in edits.get("moves", {}).items() if t is None)
    bad = [n for n in [*moves, *unplaced] if n not in labels] + [t for t in moves.values() if t not in known]
    if bad:
        raise ValueError(f"unknown objects or types in the edits: {bad[:5]}")
    after = {**labels, **moves}
    picks, dropped = load_choices(path)
    wrong = {t: n for t, n in edits.get("picks", {}).items() if after.get(n) != t}
    if wrong:
        raise ValueError(f"picks that are not members of their type after the moves: {wrong}")
    # a pick of the file whose object moved out of its type is gone
    picks = {t: n for t, n in {**picks, **edits.get("picks", {})}.items() if after.get(n) == t}
    dropped = sorted(set(dropped) | set(edits.get("dropped", [])))
    if set(dropped) - known:
        raise ValueError(f"unknown dropped types: {sorted(set(dropped) - known)}")

    path.write_text(rewrite(path.read_text(), families, moves, picks, dropped, after))
    return {"moved": len(moves), "unplaced": unplaced, "new_types": list(edits.get("new_types", {})), "picks": picks,
            "dropped": dropped}


def rewrite(text: str, families: dict, moves: dict, picks: dict, dropped: list, after: dict) -> str:
    """The new types file: header kept, families block and choices written, object lines changed in place; checked
    against the expected {object: type} (`after`) before anything is written."""
    head, body = text[:text.index("families:\n")], text[text.index("\nobjects:\n") + 1:]
    line, out = re.compile(r'^  ("?)(.+?)\1: (.+)$'), []
    for ln in body.splitlines():
        m = line.match(ln)
        out.append(f"  {m[1]}{m[2]}{m[1]}: {scalar(moves[m[2]])}" if m and m[2] in moves else ln)
    fams = "families:\n" + "".join(
        f"  {scalar(f)}:\n" + "".join(f"    {scalar(t)}: {{soft: {str(i['soft']).lower()}}}\n"
                                     for t, i in members.items())
        for f, members in families.items())
    choices = "" if not (picks or dropped) else "\n" + CHOICES_NOTE + yaml.safe_dump(
        {"picks": picks, "dropped": dropped}, sort_keys=False, width=10**9, default_flow_style=False)
    new = head + fams + choices + "\n" + "\n".join(out) + "\n"
    if yaml.safe_load(new)["objects"] != after:
        raise RuntimeError("types file rewrite would lose or change objects; nothing written")
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the report page's type edits into the GSO types file.")
    parser.add_argument("edits", type=Path, help="edits JSON from the page (Copy / Download my changes)")
    parser.add_argument("--types", type=Path, default=TYPES_FILE, help="the types file to rewrite")
    args = parser.parse_args()
    print(json.dumps(apply_edits(json.loads(args.edits.read_text()), args.types), indent=2))


if __name__ == "__main__":
    main()
