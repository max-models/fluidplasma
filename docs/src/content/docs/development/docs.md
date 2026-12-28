---
title: Building the docs
description: How this documentation site is built from Markdown pages, Jupyter tutorials and docstrings.
---

The site in `docs/` is built with [Astro](https://astro.build/) and
[Starlight](https://starlight.astro.build/). It has these kinds of pages:

- **Hand-written pages** in `docs/src/content/docs/`, as Markdown or MDX.
- **Tutorials**, converted from the Jupyter notebooks in `tutorials/` by `starlight-notebooks`.
  Each notebook is executed and its outputs (text, images, tables) are written into an MDX page.
- **Full examples**, built from Python scripts in `examples/` by `docs/tools/examples.py`.
  Each page shows the module docstring, the complete source file, and its Matplotlib plots.
  They take 20 to 40 minutes together, so a pull request into `devel` and a push to `devel` run only
  the scripts that changed and take the other plots from the site (`--reuse`). The nightly build
  runs all of them: it finds the examples that a change of the package breaks.
- **Profiling**, written by `scope-profiler site` from `profiling/profiling.yaml` and the runs in
  [max-models/profiling-catalog](https://github.com/max-models/profiling-catalog). Without
  network, or before the first run, its pages say that there are no runs yet.
- **API reference**, generated from the docstrings by
  [starlight-pydocs](https://ewels.github.io/starlight-pydocs/), one page per module.

The configuration (`defineDocs` in `docs/astro.config.mjs`), the look, the header, the notebook
tool and the build workflow come from the shared
[maxpages](https://github.com/max-models/maxpages) of the max-models projects;
change them there, and update the version in `docs/package.json` and
`.github/workflows/docs.yml` to pick up a new release.

## Requirements

- Node 22 or newer.
- The package installed with the `docs` extra: `uv sync --extra docs`.

## Commands

```bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/*.ipynb and convert them to pages
make docs-examples    # run examples/*.py and publish their plots
make profiling        # fetch the profiling runs and write their pages
make docs-dev         # live preview at http://localhost:4321/fluidplasma/
make docs-build       # the static site in docs/dist, as in CI
make docs-preview     # serve docs/dist
make docs-clean       # remove generated pages and build output
```

`make docs-notebooks` only reruns a notebook whose cells changed since the last run; pass
`FORCE=1` to rerun all of them.

## Writing tutorials

Put a Jupyter notebook in `tutorials/`. Tutorials are authored only as `.ipynb` files. Its first `# Heading` becomes the page title and the first
paragraph its description. Cell tags control the output:

| Tag                | Effect                                   |
| ------------------ | ---------------------------------------- |
| `remove-cell`      | the cell is left out of the page         |
| `hide-input`       | the code is hidden, the outputs are kept |
| `fold-input`       | the code is in a closed "Show code" box  |
| `remove-output`    | the outputs are left out                 |
| `raises-exception` | an error output is shown, not a failure  |

Math in `$...$` and `$$...$$` is rendered with KaTeX.

## Writing full examples

Put a Python script in `examples/` with a module docstring. Its first line becomes the page
title and the rest becomes the description. Leave Matplotlib figures open at the end of the
script so the docs builder can save them as plots. The complete script is shown on the page.
