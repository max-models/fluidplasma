"""Build Full examples pages from Python scripts and their Matplotlib figures.

``--reuse URL`` takes the plots of the scripts that did not change from the site at ``URL``, which
lists them in ``full-examples/manifest.json``, and runs the others. ``--changed REF`` runs only
scripts that differ from the git revision ``REF``: the pages of the others have no plots unless
they are reused.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]

# The MDX escaping of the theme's notebook tool (installed with the npm packages)
sys.path.insert(0, str(DOCS / "node_modules" / "@max-models" / "maxpages" / "tools"))
from notebooks import sanitize_markdown  # noqa: E402

ROOT = DOCS.parent
SOURCES = ROOT / "examples"
CONTENT = DOCS / "src" / "content" / "docs" / "full-examples"
PUBLIC = DOCS / "public" / "full-examples"


def source_fence(code: str) -> str:
    """Wrap the complete source without truncating long scripts."""
    ticks = "```"
    while ticks in code:
        ticks += "`"
    return f"{ticks}python\n{code.rstrip()}\n{ticks}"


def slug_of(source: Path) -> str:
    """The name of a script's page and plot folder."""
    return re.sub(r"[^a-z0-9]+", "-", source.stem.lower()).strip("-")


def digest(source: Path) -> str:
    """The hash of a script, which tells whether the site has its plots."""
    return hashlib.sha256(source.read_bytes()).hexdigest()


def changed_scripts(ref: str) -> set[Path]:
    """The scripts that differ from the git revision ``ref``."""
    command = ["git", "diff", "--name-only", "--relative", ref, "--", str(SOURCES)]
    names = subprocess.run(
        command, cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    return {ROOT / name for name in names.splitlines()}


def fetch(url: str) -> bytes:
    """Download a file of the site."""
    with urllib.request.urlopen(url, timeout=30) as response:
        return response.read()


def site_manifest(site: str) -> dict[str, dict]:
    """The scripts and numbers of plots of the site; empty if it has no manifest yet."""
    try:
        return json.loads(fetch(f"{site}/full-examples/manifest.json"))
    except (OSError, ValueError) as error:
        print(f"[examples] no plots to reuse from {site}: {error}")
        return {}


def reuse_plots(source: Path, site: str, manifest: dict[str, dict]) -> int | None:
    """Download the plots of a script that is the same on the site; None if it is not."""
    slug = slug_of(source)
    entry = manifest.get(slug)
    if entry is None or entry["source"] != digest(source):
        return None
    try:
        names = [f"plot-{index}.png" for index in range(1, entry["plots"] + 1)]
        plots = {name: fetch(f"{site}/full-examples/{slug}/{name}") for name in names}
    except OSError as error:
        print(f"[examples] cannot reuse the plots of {slug}: {error}")
        return None
    (PUBLIC / slug).mkdir(parents=True)
    for name, plot in plots.items():
        (PUBLIC / slug / name).write_bytes(plot)
    return len(plots)


def run_example(source: Path) -> int:
    """Run one script and save its open figures; returns their number."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = PUBLIC / slug_of(source)
    output.mkdir(parents=True)
    plt.close("all")
    previous, arguments = Path.cwd(), sys.argv
    try:
        os.chdir(source.parent)
        sys.argv = [str(source)]  # not the options of this tool
        runpy.run_path(str(source), run_name="__main__")
    finally:
        os.chdir(previous)
        sys.argv = arguments
    numbers = plt.get_fignums()
    for index, number in enumerate(numbers, start=1):
        figure = plt.figure(number)
        figure.savefig(output / f"plot-{index}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    return len(numbers)


def write_page(source: Path, order: int, plots: int | None) -> tuple[str, str]:
    """Publish a script's docstring, source and plots (None: not run, none to show)."""
    slug = slug_of(source)
    code = source.read_text()
    docstring = ast.get_docstring(ast.parse(code))
    if not docstring:
        raise ValueError(f"{source}: a module docstring is required")
    title, _, description = docstring.partition("\n")
    title = title.strip().rstrip(".")
    description = description.strip()
    summary = description.split("\n\n", 1)[0].replace("\n", " ") or title
    images = [
        f"![Plot {index} from {title}](/fluidplasma/full-examples/{slug}/plot-{index}.png)"
        for index in range(1, (plots or 0) + 1)
    ]
    if plots is None:
        images = ["This preview did not run the example."]
    page = [
        "---",
        f"title: {json.dumps(title)}",
        f"description: {json.dumps(summary)}",
        "sidebar:",
        f"  order: {order}",
        "---",
        "",
        sanitize_markdown(description) if description else "",
        "",
        "## Python source",
        "",
        source_fence(code),
        "",
        "## Plots",
        "",
        "\n\n".join(images) if images else "This example does not produce plots.",
        "",
    ]
    CONTENT.mkdir(parents=True, exist_ok=True)
    (CONTENT / f"{slug}.mdx").write_text("\n".join(page))
    return title, summary


def main() -> None:
    """Regenerate all Full examples pages and assets."""
    parser = argparse.ArgumentParser(description="Build the Full examples pages.")
    parser.add_argument(
        "--reuse",
        metavar="URL",
        help="take the plots of unchanged scripts from this site",
    )
    parser.add_argument(
        "--changed", metavar="REF", help="run only scripts that differ from REF"
    )
    args = parser.parse_args()

    shutil.rmtree(CONTENT, ignore_errors=True)
    shutil.rmtree(PUBLIC, ignore_errors=True)
    examples = sorted(SOURCES.glob("*.py"))
    manifest = site_manifest(args.reuse) if args.reuse else {}
    to_run = set(examples) if args.changed is None else changed_scripts(args.changed)
    listing = []
    published = {}
    for order, source in enumerate(examples, start=1):
        plots = reuse_plots(source, args.reuse, manifest) if args.reuse else None
        action = "not run" if plots is None else "reused"
        if plots is None and source in to_run:
            plots, action = run_example(source), "run"
        slug = slug_of(source)
        if plots is not None:
            published[slug] = {"source": digest(source), "plots": plots}
        title, summary = write_page(source, order, plots)
        listing.append(f"- [{title}](/fluidplasma/full-examples/{slug}/): {summary}")
        print(f"[examples] {source.name}: {action}, {plots or 0} plots", flush=True)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    (PUBLIC / "manifest.json").write_text(json.dumps(published, indent=2) + "\n")
    CONTENT.mkdir(parents=True, exist_ok=True)
    (CONTENT / "index.md").write_text(
        "---\ntitle: Full examples\ndescription: Complete Python scripts and their plots.\n"
        "sidebar:\n  order: 0\n---\n\n"
        "Complete Python examples are listed below. Each page shows the script and its plots.\n\n"
        + "\n".join(listing)
        + "\n"
    )


if __name__ == "__main__":
    main()
