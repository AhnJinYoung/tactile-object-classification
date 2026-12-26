"""Download the robot and object models the MuJoCo scene is built from into the git-ignored `third_party/`.

Run once before using `tacfind.envs`: `python scripts/fetch_assets.py`. Idempotent: a repository that is already at
its pinned commit is left alone. Only the needed files are fetched (shallow, sparse, blob-filtered clones).
`--all` also fetches every other object of the YCB mesh repository (`ycb.CATALOGUE`, 78 objects, about 170 MB with
the git objects twice that) for the object gallery and the lift check; training needs only the library objects.
"""

import argparse
import subprocess
from pathlib import Path

from tacfind.envs.ycb import CATALOGUE, SPLITS

ROOT = Path(__file__).resolve().parents[1] / "third_party"
LIBRARY = list(dict.fromkeys(n for table in SPLITS.values() for n in table))  # every split's objects

# name: (repository, pinned commit, sparse-checkout patterns, license)
ASSETS = {
    "mujoco_menagerie": (
        "https://github.com/google-deepmind/mujoco_menagerie",
        "eea4c7431b63da8278b0ff31638e0b0e941cec0e",
        ["/universal_robots_ur10e/*.xml", "/universal_robots_ur10e/LICENSE", "/universal_robots_ur10e/assets/",
         "/unitree_g1/*.xml", "/unitree_g1/LICENSE", "/unitree_g1/assets/"],
        "BSD-3-Clause",
    ),
    "sharpa": (
        "https://github.com/sharpa-robotics/sharpa-urdf-usd-xml",
        "87de65dc893569ea638a69853ef6340008898eb1",
        ["/wave_01/right_sharpa_wave/*.xml", "/wave_01/right_sharpa_wave/meshes/", "/LICENSE*"],  # no USD files
        "Apache-2.0",
    ),
    # BrainCo Revo 2 hand, version 2.0.1 (the G1 setting, tacfind/robots/)
    "revo2_description": (
        "https://github.com/BrainCoTech/revo2_description",
        "1ae4522df48e01e4471b7ea6cc67f85a042d289e",
        ["/LICENSE", "/urdf/*.urdf", "/meshes/"],
        "Apache-2.0",
    ),
    # Unitree's own G1 + BrainCo model: the pose of the hand on the wrist and the adapter plate between them
    "unitree_ros": (
        "https://github.com/unitreerobotics/unitree_ros",
        "7a48a28ab993614b8cd2059ddcb9b91ba4780d6f",
        ["/LICENSE", "/robots/g1_with_brainco_hand/*.urdf", "/robots/g1_with_brainco_hand/meshes/*_base2_link.STL"],
        "BSD-3-Clause",
    ),
    # YCB Google-16k scans with CoACD collision hulls, only the objects of the libraries (about 3 MB each)
    "ycb": (
        "https://github.com/elpis-lab/YCB_Dataset",
        "9e8c6488a2ff673d9aa48a91492fb89423c1b106",
        ["/LICENSE", "/README.md", "/scripts/ycb_mass.json"] + [f"/ycb/{name}/" for name in LIBRARY],
        "repository MIT; YCB models CC BY 4.0 (ycbbenchmarks.com)",
    ),
}


def git(*args: str, cwd: Path, check: bool = True) -> str:
    """Run a git command in `cwd` and return its stdout."""
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True).stdout.strip()


def fetch(name: str, url: str, sha: str, patterns: list[str]) -> None:
    """Sparse-checkout `patterns` of `url` at commit `sha` into `third_party/<name>` (shallow, blob-filtered)."""
    dest = ROOT / name
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        git("init", "-q", cwd=dest)
        git("remote", "add", "origin", url, cwd=dest)
    git("sparse-checkout", "set", "--no-cone", *patterns, cwd=dest)
    if git("rev-parse", "--verify", "-q", "HEAD", cwd=dest, check=False) == sha:
        print(f"{name}: up to date at {sha[:10]}")
        return
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha, cwd=dest)
    git("checkout", "-q", "--force", sha, cwd=dest)
    print(f"{name}: checked out at {sha[:10]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true",
                        help="every YCB object of the mesh repository, not only the library")
    if parser.parse_args().all:
        ASSETS["ycb"][2].extend(f"/ycb/{name}/" for name in CATALOGUE if name not in LIBRARY)
    for name, (url, sha, patterns, license_) in ASSETS.items():
        fetch(name, url, sha, patterns)
        print(f"  license: {license_} (see {url})")
