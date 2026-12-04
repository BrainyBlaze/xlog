# Release Process

XLOG's release boundaries for crates, Python wheels, CLI archives, CUDA validation, and the xlog.md docs deployment.

<Note>
For contributors — how XLOG is released internally. If you just want to install
and use XLOG, you do not need this page.
</Note>

This page explains how a release is built, validated, and published. It covers
release mechanics only, not promises about which features are available.
`CHANGELOG.md` records which tagged release first contains a change. Contributor
pull requests do not edit it. `release-plz` generates package-specific entries from
Conventional Commit history in the maintainer-owned release pull request.

To refresh its unpublished notes, use Python 3.11 or newer with `release-plz`
0.3.157 on `PATH`. Commit package inputs first and run from an attached branch:

```bash
python3.11 scripts/update_release_changelog.py
```

The command runs the generator in an independent temporary Git clone, replaces
the unpublished package sections, and preserves handwritten `[Unreleased]` notes
and released history. It refuses to rewrite a version with an existing release
tag. `release-plz.toml` normalizes misplaced breaking markers and historical
internal phase prefixes before generating entries. This command does not commit,
push, tag, or publish; merging the preparation pull request is not release
acceptance.

XLOG separates source integration from release acceptance. GitHub Actions check
source hygiene, compile the full Rust workspace in host-only no-CUDA mode
(`XLOG_NO_CUDA_CHECK=1`), and run pure-CPU crate test suites. GPU builds are
explicit manual LOCAL operations, never CI jobs; CUDA runtime/integration
suites, benchmarks, and certifications are manual. Release preparation and
publication are maintainer procedures, not automatic main-push workflows.

## Published Artifacts

Public releases target:

- Linux `x86_64`;
- NVIDIA CUDA Toolkit 12.x or 13.x;
- crates.io packages for the public Rust crates;
- `pyxlog` Python wheels;
- GitHub release CLI archives for `xlog`.

Release tooling reads package versions from the workspace manifests. Do not copy
that value into documentation: use the changelog and tagged release metadata as
the authoritative record.

## Rust Package Boundary

Not every crate in the workspace is published. The two lists below split the
workspace into what goes to crates.io and what stays internal.

Publishable crates:

- `xlog-cli`
- `xlog-core`
- `xlog-cuda`
- `xlog-gpu`
- `xlog-ir`
- `xlog-logic`
- `xlog-prob`
- `xlog-runtime`
- `xlog-solve`
- `xlog-stats`

Workspace packages that are not published to crates.io:

- `pyxlog`
- `xlog-neural`
- `xlog-induce`
- `xlog-world-model`
- `xlog-cuda-tests`
- `xlog-integration`

`pyxlog` ships as a Python package on PyPI, not as a crates.io Rust crate.

## CUDA Artifact Model

XLOG runs GPU kernels, and those compiled kernels are not checked into the tree.
The CUDA source lives under `crates/xlog-cuda/kernels`. The Rust build and
packaging scripts compile it into the binary artifacts.

At runtime, XLOG looks for a compiled kernel in four places, in this order:

1. `XLOG_CUBIN_DIR` (an environment variable pointing at a kernel directory);
2. a `kernels/` folder next to the installed package or binary;
3. Cargo's `OUT_DIR`, used for source-tree builds;
4. embedded portable PTX — GPU assembly compiled into the Rust binary as a
   last-resort fallback.

Release archives and Python wheels include pre-staged kernel artifacts. This lets
consumers run GPU code without recompiling kernels the first time.

## GPU Release Validation

GitHub-hosted CI neither builds nor exercises the GPU path. There is no CUDA,
wheel, benchmark, or package-publication workflow in Actions. Before publication,
a maintainer selects the complete manual validation script under the applicable
runtime/resource authority; all GPU compilation is LOCAL:

```bash
scripts/validate_release_gpu.sh --mode release
```

This script requires CUDA hardware and
`XLOG_PINNED_CORPUS_ROOT` pointing to the exact clean corpus checkout described
in [CUDA Certification](/architecture/certification). It sets
`XLOG_REQUIRE_CUDA=1`, builds the release artifacts, creates a fresh virtual
environment with the host's site packages visible, and force-installs the exact
wheel without resolving dependencies. It verifies the imported native module,
runs the native relation-provenance and API suites, and runs the resident runtime
feature plus exact preparation, production, scaling, and semantic acceptance
filters. It rejects missing, ignored, skipped, or count-mismatched test output.
The remaining gates cover probabilistic GPU behavior, CUDA certification, and
packaged-kernel layout. A green GitHub-hosted CI run does not satisfy this gate —
only a passing complete GPU run does.

## Docs Deployment

The public docs live at `https://xlog.md`. Here is how a change to them reaches
that site.

Source pages are MDX files under `docs/`. The GitHub workflow
`.github/workflows/docs.yml` is manual only. It pins Node 22 and `mint@4.2.666`,
generates rustdoc without compiling GPU artifacts, validates the Mintlify site,
and uploads the exported static bundle. With `publish=true` from reviewed `main`,
a separate write-scoped job adds a commit to `docs-dist`. It never force-pushes.

DigitalOcean App Platform serves the `docs-dist` branch, configured by
`.do/docs-app.yaml`. That app owns both `xlog.md` and `www.xlog.md`.

The generated static HTML is never hand-edited in the source tree. To change the
docs, edit the MDX in `docs/`, then explicitly select validation/export and,
when publication is authorized, the manual `docs-dist` publication option.

## Source and package availability

The documentation site follows the source tree, while crates, wheels, and CLI
archives are immutable release artifacts. A documented API can therefore appear
in a source build before every package index contains it. Check `CHANGELOG.md`
or the selected artifact's release notes before depending on a newly documented
surface. Feature pages use factual "available since" statements where a stable
first release is known instead of maintaining a duplicate list on this page.

Two runtime behaviors are available since 0.12.0: chunked
multiway unions for same-head rule outputs, with a byte budget controlled by
`XLOG_UNION_CHUNK_BYTES`, and `warning[W0510]` on stderr when an imported module
declares a pragma, since pragmas apply only in the entry file.

## Required Secrets

Only the authorized maintainer's manual publication process needs crates.io,
PyPI, and GitHub release credentials. Source CI does not consume publishing
secrets. Supply credentials securely to the local publication tools; do not
commit tokens or generated credentials, and do not put them in build artifacts.

## Release Checklist

For a release candidate:

1. Confirm `CHANGELOG.md` separates `[Unreleased]` from the target release.
2. Pass source CI; select docs validation manually.
3. Build GPU artifacts explicitly and locally, and complete the authorized
   manual CUDA release validation on a supported execution host.
4. Inspect the exact Python wheel and CLI archive layouts.
5. Publish Rust crates, Python wheels, and GitHub release artifacts only under
   separate release authority; main-push Actions do not publish packages.
6. Select docs publication explicitly and confirm `xlog.md` serves that export.
