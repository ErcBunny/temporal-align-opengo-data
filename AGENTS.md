# Agent notes

## Code changes

- Keep audit entry scripts limited to usage and `main()`; put dataset-specific logic in `src/audits/<dataset>/`
  and shared logic in `src/audit_core/`.
- Keep `src/reconstruct.py` standalone: it must not import this repository's packages. When readers, frame
  grids or alignment-file fields change, update it alongside the audit implementation and run
  `python src/tests/test_reconstruct.py`.

## Repository cleanliness and path boundaries

- Keep raw datasets, participant records, temporary files, logs, caches, exploratory code/results and ignored
  files out of tracked changes. Never force-add ignored files or introduce symlinks to expose them.
- Do not leak machine-specific paths, usernames, mount points, parent/sibling repository paths or private
  download/share URLs into code defaults, examples, documentation, HTML, embedded data or comments. Use
  configurable data roots and portable placeholders such as `DATA_DIR`. A generic dataset-relative layout
  required by `reconstruct.py` is appropriate; the developer's actual storage location is not.
- Published documentation and pages must stand on their own. Research material elsewhere may inform them,
  but do not include its directory layout, scratch classifications, file-moving history or conversation history.
- Do not link readers to local datasets (`data/public`), `scratch`, ignored files or generated working outputs
  (`audit_ws`). A link working on this machine does not make it a distributable dependency.
- A generated audit release's index, alignment file and standalone
  `reconstruct.py` may link to each other within that release. Keep those links relative and self-contained;
  this does not authorize adding ignored working outputs to Git or linking to them from tracked documentation.

## Documentation consistency

- Generate each release batch from one fixed source/configuration state; do not edit generating
  inputs during the batch. Keep local run logs out of distributed releases.
- Keep the paper index, audit notes, package docstrings, configuration, report/page generators and alignment
  metadata consistent when a change affects them. Update the generating source for generated descriptions;
  do not fix only a rendered output. Check affected names, years, titles, dataset IDs, counts, scope and links.
- Renaming or moving a referenced file requires updating its references. Local links must target files that
  are tracked or intentionally included in the same change, or files packaged together in an audit release.
  Do not rely on an ignored file merely because it exists locally.
- Before delivery, inspect the complete change, including newly added files, for forbidden paths, links and
  embedded content. Check relevant `.gitignore` rules and local link targets. Review
  `git status` and the diff for accidental data or exploratory artifacts, and run `git diff --check`.

## Commits

End every agent-made commit message with a blank line and a `Co-authored-by:` trailer identifying the agent.

## Test environment

Prefer an installed conda/mamba environment with working GPU support, pytest and the audit dependencies
for running audits and tests. Verify that the environment can access CUDA; if no suitable GPU environment
is available, use a suitable CPU environment and report the limitation. Do not
prescribe or publish a machine-local environment name, or assume the shell's default Python has the
dependencies. See `src/tests/README.md` for selection, activation and CPU/CUDA commands. Pytest-based direct
script entry points also require pytest. Run CPU and CUDA checks in separate processes with `AUDIT_DEVICE`
set explicitly. An explicit CPU pytest session hides CUDA before collection, so GPU-only tests skip even
on a GPU host; the CUDA run verifies those paths separately. Exercise CPU, local CUDA and shared CUDA
paths when available. GPU-only tests must explicitly skip when CUDA is unavailable. Report passed, skipped,
failed and error counts separately, with the tested source state, device environment and dependency versions.

## Resource use

- Run independent audits and worker pools concurrently to maximize available CPU, GPU, memory and I/O
  utilization. Size concurrent jobs and worker counts to the available resources.
- Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before importing numerical libraries
  when needed to prevent thread oversubscription, such as with multiple worker processes. These limits
  are conditional, not required for every command.
- Prefer vectorized operations and parallel computing where they improve utilization and throughput.
- Wrap process pools that call GPU fitting in `runner.gpu_server()` so workers share one GPU process.
  Use `AUDIT_DEVICE=cpu` to force the CPU path.
- If possible, run audits and experiments and evaluation for different datasets in parallel to shorten test time.
