"""Process titles: on a shared server every job of ours shows in ps / top / nvidia-smi as `<name><suffix>`.

The suffix (e.g. the user's tag, `_ahn`) comes from the environment variable `TACFIND_PROC_SUFFIX`, set in the shell
or the git-ignored `.env`, so nothing personal lives in this public repository. Entry points call `set_title` first.
"""

import os

from setproctitle import setproctitle


def set_title(name: str) -> str:
    """Set this process's title to `name` + $TACFIND_PROC_SUFFIX (spaces become underscores); returns the title."""
    title = f"{name}{os.environ.get('TACFIND_PROC_SUFFIX', '')}".replace(" ", "_")
    setproctitle(title)
    return title
