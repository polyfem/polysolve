# Documentation maintenance

The top-level README contains curated explanations and complete C++ programs.
The three `*-solver-spec.json` files own all parameter descriptions and defaults.
Generated references are build artifacts and are not committed.

The C++ API is generated from `src` using `Doxyfile`, with the top-level README as its
landing page. Install Doxygen, Graphviz, and Python 3, then run `doxygen Doxyfile` from the
repository root; open `build-doxygen/html/index.html`. Documentation warnings
fail the build. CI uses Doxygen 1.9.8, matching PolyFEM's deployment. A Markdown
filter rewrites repository links in the README for the API site as well.

The Doxygen theme in `docs/_doxygen` is copied from PolyFEM's
`docs/_doxygen` at commit `217265144302feff88ea3535fdf24bc4a1defe69`.
It includes Doxygen Awesome's sidebar styling, dark-mode toggle, code-copy
buttons, heading links, and PolyFEM's custom header, footer, and CSS. The header
uses PolySolve's project metadata and repository URL. The upstream theme's MIT
license is preserved in that directory. Its jQuery dependency is vendored from
Doxygen 1.9.8's `templates/html/jquery.js` so the copied theme also works with
newer local Doxygen versions that no longer bundle jQuery.

To generate website pages locally, use a JSON Specification Engine checkout
(the revision in `cmake/recipes/jse.cmake` is tested in CI):

```sh
python -m pip install -r /path/to/json-spec-engine/requirements.txt
python docs/generate.py --jse /path/to/json-spec-engine --output build-docs
```

This writes `polysolve-overview.md` and `polysolve-reference/{linear,nonlinear,mixed-integer}.md`.
Generation fails if a specification lacks a description or has a parameter
unreachable by the renderer. README links to repository files become GitHub
links so they also work on the website. Use `--source-ref COMMIT` to link to
the exact revision being published.

Enable `POLYSOLVE_WITH_DOC_EXAMPLES` to compile and run the README's C++ blocks;
the build instructions in the README show the full command. Each C++ block must
be a complete program with a unique `<!-- example: name -->` marker. CMake
extracts the blocks into the build directory and registers CTest tests labelled
`documentation`. Editing the README triggers re-extraction on the next build.
Keep result checks active in Release builds; do not use `assert` for them.

The Documentation workflow runs the programs in Debug and Release with both
sparse index sizes. It also generates all reference pages and uploads a preview
artifact for pull requests. Python examples describe the separately maintained
Python binding package and are not executed by this C++ repository's CI.

## Website integration

The companion change belongs in `polyfem/polyfem.github.io` on its `docs` branch:

1. After cloning PolySolve and JSON Specification Engine in
   `.github/workflows/build.yml`, run
   `python ./polysolve/docs/generate.py --jse ./json-spec-engine --output ./docs --source-ref "$(git -C polysolve rev-parse HEAD)"`.
2. Replace the single PolySolve navigation entry with an overview at
   `polysolve-overview.md`, the three generated parameter pages, and a C++ API
   link to `https://polyfem.github.io/polysolve/`.
3. Build the site before deployment, and validate website pull requests without
   deploying them.

After the companion website change is merged, add the Actions secret
`PAT_TOKEN` to PolySolve. It needs **Actions: write** access to
`polyfem/polyfem.github.io` to dispatch `build.yml` on the `docs` branch. The
ordinary `GITHUB_TOKEN` cannot dispatch a workflow in another repository.
Use an organization-managed credential scoped to that website repository.

The workflow follows `polyfem/polyfem/.github/workflows/docs.yml`: it builds
Doxygen, publishes the API, then uses `PAT_TOKEN` to request the main website
build. API deployment uses GitHub's `configure-pages`, `upload-pages-artifact`,
and `deploy-pages` actions with the repository's `GITHUB_TOKEN`.
In PolySolve's **Settings → Pages → Build and deployment**, select **GitHub
Actions** as the source. See [GitHub's custom Pages workflow documentation](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).
The API URL is
`https://polyfem.github.io/polysolve/`. The guide and parameter pages use
`/polysolve-overview/` and `/polysolve-reference/` so they do not collide with
the project site's `/polysolve/` prefix.

Manual runs on `main` also publish the API and request a website rebuild. Pull
requests and manual runs on other branches only produce preview artifacts.

Relevant pushes to PolySolve's `main` branch request a website rebuild only
after the documentation examples and reference generation pass. Pull requests
never dispatch a rebuild. A website rebuild publishes the current PolySolve
default branch. Before the documentation branch is merged there, its preview
is the CI artifact. Website changes also retain their own push and manual
rebuild triggers.
