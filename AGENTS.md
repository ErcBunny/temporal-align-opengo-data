# Agent notes

## Be transparent & interactive

- When you start thinking, tell me what u are about to reason. During thinking, at key stages inform user about your thoughts.
- Do not keep user waiting for you to think without info for a long time.
- Notify user about your decisions, steps, and milestones.
- Always ask questions if you are unsure or need input from users or making assumptions that are gonna shape your implementation.
- If you have trouble doing some tasks (stuck for a while), stop searching for walkarounds, ask user to provide more info.
- DO NOT DO WHAT IS NOT ASKED or not necessary. Responding TO-THE-POINT in a timely fashion is much preferred. If you really think some extra effort is worth the time, inform the user and let the user decide.

## Code changes

- Keep the audit entry `src/run_audit.py` limited to usage, dispatch and stage selection; put each dataset's
  audit logic in `src/audits/<dataset>/` (its `run.py` and modules) and shared logic in `src/audit_core/`.
- Keep the shared L/R training entry `src/train_lr.py` limited to usage, stage selection and input preflight; put
  training logic in `src/lr_train/` (corpus, train, calibrate). The learned L/R audits (imbalansense, gaitvibe,
  wipperman) are inference-only: they copy the model bundle selected by `cfg/train_lr.yaml`'s `paths.out` and never
  train or recalibrate it. A selected audited dataset with missing, unreadable or empty inputs must stop the
  trainer with the complete list before any costly stage. The bundle (`audit_ws/lr_model/` by default) is a build
  artifact: releases link to their own copied `model/`, never to the shared bundle.
- Keep `src/reconstruct.py` standalone: it must not import this repository's packages. When readers, frame
  grids or alignment-file fields change, update it alongside the audit implementation and run
  `python src/tests/test_reconstruct.py`. Do not copy it into `audit_ws`; the alignment file points to
  `src/reconstruct.py` in the repository.
- Don't always rely on full runs to test your code, they can be time consuming and expensive. Plan wisely.
  Actually, prefer not running full audit when there are other ways to verify changes. Only run full audits
  if asked or when necessary.
- Do not run full tests, unless u are doing a final check before commit.
  Running the full test suite is before finalizing is strictly forbidden.
  However, u could run specific tests directly related to your implementation, for smoke tests only.

## Repository cleanliness and path boundaries

- Keep raw datasets, participant records, temporary files, logs, caches, exploratory code/results and ignored
  files out of tracked changes. Never force-add ignored files or introduce symlinks to expose them.
- Reserve `audit_ws/<dataset>/` exclusively for that dataset's latest final audit deliverables: its index,
  recording pages, alignment file, release configuration, required assets and final model/report tables. Keep
  `audit_ws` organized by dataset, ready to browse and use. It is not an experiment workspace; being ignored by
  Git does not relax this boundary. The standalone `src/reconstruct.py` stays in the repository and is not a
  release asset.
- Put experimental work under `scratch/<task>/`: experiment and comparison scripts, test harnesses,
  source/configuration snapshots, before/after runs, candidate outputs, intermediate data, caches, logs,
  profiling results, pytest/JUnit reports, rendering/staging directories, and local preview-server code,
  logs and PID files. Do not put these in `audit_ws`, including hidden working directories.
- Choose output locations before starting a run. Generate and compare experimental batches in `scratch`,
  then move only the validated final dataset deliverables into `audit_ws/<dataset>/`. Archive superseded
  batches in `scratch`; do not leave historical, comparison or backup batch directories in `audit_ws`.
- Before reporting completion, inspect `audit_ws` itself: only dataset directories and their final
  deliverables may remain. Check the final index and its relative assets/links at the published location.
  When providing a local preview, verify the actual HTTP entry point; keep its supporting files in
  `scratch`. Report the canonical dataset location and working entry point, not an experiment directory.
- Do not leak machine-specific paths, usernames, mount points, parent/sibling repository paths or private
  download/share URLs into code defaults, examples, documentation, HTML, embedded data or comments. Use
  configurable data roots and portable placeholders such as `DATA_DIR`. A generic dataset-relative layout
  required by `src/reconstruct.py` is appropriate; the developer's actual storage location is not.
- Published documentation and pages must stand on their own. Research material elsewhere may inform them,
  but do not include its directory layout, scratch classifications, file-moving history or conversation history.
- Do not link readers to local datasets (`data/public`), `scratch`, ignored files or generated working outputs
  (`audit_ws`). A link working on this machine does not make it a distributable dependency.
- A generated audit release's index and alignment file may link to each other within that release. Keep those
  links relative and self-contained; the repository's `src/reconstruct.py` is not copied into the release.
  This does not authorize adding ignored working outputs to Git or linking to them from tracked documentation.
- NEVER document specific run results in any document files or comments, numbers are strictly prohibited
  as they can go stale. Qualitative comments can stay.
- NEVER document code changes from commit to commit, the document and comments stay up to date with
  the newest behaviour and features.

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
Do not commit automatically without approval.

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
