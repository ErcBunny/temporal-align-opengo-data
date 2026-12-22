# OpenGo temporal alignment audits

Code for verifying and correcting the time alignment of Moticon OpenGo pressure-insole recordings in
public datasets.

- **Reference audits** pair each insole with the dataset's independent time reference (such as optical
  motion capture, Xsens, or a native BVH), fit piecewise offsets and rates, and validate with
  independent checks.
- **Learned L/R audits** compare the two insoles directly when no reference exists.
- **Deliverables**: an alignment JSON per dataset, interactive evidence pages, and a standalone
  reconstruction script.

## Datasets

Grouped by audit type: Reference first, then L/R. Within each group, newest first; entries from the
same year are alphabetical. `Reference` uses an independent time reference; `L/R` compares the two
insoles.

| Year | Dataset | Timing basis | Audit | Links |
|---|---|---|---|---|
| 2026 | HUMAPS-4D | Optical motion capture; insole and arm IMU | Reference | [note](doc/audit_note/dataset/humaps.md) · [data](https://humaps4d.wp.imt.fr/) |
| 2026 | PRISM | Optical motion capture and SMPL; insole and Xsens sites | Reference | [note](doc/audit_note/dataset/prism.md) · [data](https://ryosukehori.github.io/grip-project/) |
| 2026 | Step2Motion | Native BVH; per-foot acc/angvel; Hips-proxy Newton check | Reference | [note](doc/audit_note/dataset/step2motion.md) · [data](https://gvv-assets.mpi-inf.mpg.de/step2motion/) |
| 2026 | WearGait-PD | Dorsal-foot Xsens; walkway validation | Reference | [note](doc/audit_note/dataset/wgpd.md) · [data](https://doi.org/10.7303/syn52540892) |
| 2026 | WHIP | Released three-point foot reference; Newton check | Reference | [note](doc/audit_note/dataset/whip.md) · [data](https://doi.org/10.17617/3.ZGVC7M) |
| 2025 | Castellaz ADL | Xsens MVN per foot; author sync baseline; Newton/force checks | Reference | [note](doc/audit_note/dataset/castellaz.md) · [data](https://doi.org/10.4121/3a5923e1-bf6b-4825-bc43-2a73bb7006cd) |
| 2023 | Grouvel (HGOM) | QTM and force plates; Physilog master clock | Reference | [note](doc/audit_note/dataset/hgom.md) · [data](https://doi.org/10.26037/yareta:xkxgaw6ewjdhfntdhtj7upepxy) |
| 2023 | KEDL | Qualisys and treadmill; insole and Xsens suit | Reference | [note](doc/audit_note/dataset/kedl.md) · [data](https://doi.org/10.5281/zenodo.6457662) |
| 2022 | UnderPressure | Xsens MVNX; missing-timestamp repair | Reference | [note](doc/audit_note/dataset/underpressure.md) · [data](https://doi.org/10.57745/FYXKXY) |
| 2026 | GaitVibe | Left vs right insole; Vicon/geophone not used | L/R | [note](doc/audit_note/dataset/gaitvibe.md) · [data](https://doi.org/10.5281/zenodo.18345014) |
| 2026 | ImbalanSense | Left vs right insole | L/R | [note](doc/audit_note/dataset/imbalansense.md) · [data](https://doi.org/10.5281/zenodo.20924766) |
| 2024 | Wipperman | Left vs right insole | L/R | [note](doc/audit_note/dataset/wipperman.md) · [data](https://github.com/regeneron-mpds/wipperman_digital_wearable_insole_ML) |

## Quick start

### Environment

```bash
mamba env create -f environment.yml
mamba activate opengo-audit
```

`environment.yml` includes the audit, reconstruction and test dependencies, plus PyTorch (CUDA 12.8),
Triton and scikit-learn. Change the PyTorch pin if your driver needs another CUDA build.

Verified on an x86_64 machine (AMD Ryzen 9 9950X) with an NVIDIA GeForce RTX 5090 (CUDA 12.8),
running Ubuntu 26.04.1 LTS. The file is a direct export of that working environment, so it may contain
more packages than the audit strictly needs.

#### macOS (Apple Silicon)

The audits also run on Apple Silicon through PyTorch's Metal (MPS) backend. Running the audits on macOS is
not recommended because MPS remains considerably slower than CUDA. `environment.yml` is a Linux/CUDA
export, so its CUDA and Triton pins do not apply there; use a native `osx-arm64` environment
with an MPS-enabled PyTorch build and the same audit dependencies. Select the backend explicitly with
`AUDIT_DEVICE=mps`; `auto` prefers CUDA, then MPS, then the NumPy CPU path.

```bash
AUDIT_DEVICE=mps python src/run_audit.py cfg/audit_humaps.yaml
```

MPS fitting is substantially faster than the NumPy CPU path on the same machine. MPS has no float64, so
the fitting kernels run in float32 and their decisions are checked against the NumPy baseline
(`AUDIT_DEVICE=cpu`); parameters on flat search plateaus can still differ slightly. The cell objectives
are fused with `torch.compile` when MPS Inductor supports them, so the first request of a process pays a
one-time compile cost.

One server process holds the accelerator and serves all workers. For recordings whose fitting buffers are
very large, lower `run.jobs` or set `AUDIT_LOCAL_GPU=1` to let each worker use the accelerator directly,
at the cost of concurrency. `run_reference_audits.sh`'s memory budgets are measured for CUDA, so run the
reference audits sequentially on MPS. The L/R trainer and the learned audits run on MPS as well; automatic
mixed precision stays off because it is CUDA-only.

### Data

Extract each dataset at its shipped default. The configs then run as-is; `data/` is ignored by Git.
The table uses the same grouping and order as above. A shallow snapshot is in
[`data_public_tree.txt`](data_public_tree.txt).

| Year | Dataset | Audit | Place at | Contents |
|---|---|---|---|---|
| 2026 | HUMAPS-4D | Reference | `data/public/humaps` | `Pressure/`, `IMU/`, `Motion_Capture/`, `Measures/` |
| 2026 | PRISM | Reference | `data/public/prism` | `<subject>/<take>.pkl` |
| 2026 | Step2Motion | Reference | `data/public/step2motion` | `<recording>/<take>.{bvh,txt,json}` |
| 2026 | WearGait-PD | Reference | `data/public/wgpd` | Version 1/2 directories, one CSV per take |
| 2026 | WHIP | Reference | `data/public/whip/data` | `<sequence>/actions/<action>.tar` |
| 2025 | Castellaz ADL | Reference | `data/public/castellaz/4TU_repo/Data` | `Subject*/raw/{PI,MVN,FS}/dataFiles/`; `getSubjectData.m` beside `Data/` |
| 2023 | Grouvel (HGOM) | Reference | `data/public/hgom/researchdata` | `P<nn>_S<nn>/RAW_DATA/` plus supplementary Excel files |
| 2023 | KEDL | Reference | `data/public/kedl/Processed_data` | `Subj<nn>/{Insole,Qualisys,Xsens}/`; `Raw_data/` beside it for Subj05 |
| 2022 | UnderPressure | Reference | `data/public/underpressure` | `S<n>-insoles/S<n>/{moticon.txt,sync.csv}/`, `S<n>-mocap-mvnx/S<n>/xsens.mvnx/` |
| 2026 | GaitVibe | L/R | `data/public/GaitVibe` | `Stage 2_*/P<k>/Pressure Insole/*.txt` |
| 2026 | ImbalanSense | L/R | `data/public/imbalansense` | `raw_recordings/*.txt`, `metadata.csv` |
| 2024 | Wipperman | L/R | `data/public/wipperman_digital_wearable_insole_ML` | `data/Moticon_timeseries/raw/*.txt` |

Extras:

- **UnderPressure** also needs `src/public/UnderPressure/dataset/subjects.csv` (`data.subjects`).
- **PRISM** optionally reads SMPL models at `data.smpl_dir`; see [`src/public/smpl/readme.md`](src/public/smpl/readme.md).
- **WearGait-PD** writes a cache under `data.cache_dir`; keep it writable.
- **HUMAPS-4D** stages pages under `scratch/`; set `AUDIT_SCRATCH_DIR` if needed.

### Run

```bash
# 1. Reference audits: write the alignment files used by training.
for cfg in humaps prism step2motion wgpd whip castellaz hgom kedl underpressure; do
    python src/run_audit.py cfg/audit_$cfg.yaml
done

# 2. Train the shared L/R model on those alignment files.
python src/train_lr.py cfg/train_lr.yaml
# Stages: corpus, train, calibrate, evaluate, readoff.

# 3. L/R audits: copy the trained bundle at paths.model; never train.
for cfg in gaitvibe imbalansense wipperman; do
    python src/run_audit.py cfg/audit_$cfg.yaml
done
```

The reference audits are independent. On a single-GPU machine, `run_reference_audits.sh` schedules them
concurrently: it reserves each audit's measured peak GPU memory, starts the audits in a fixed order while
their reservations fit `BUDGET_MIB`, and keeps at most `MAX_RUNNING` alive, so the memory-heavy audits
serialize while the long and short audits fill the gaps. Outputs stay at their config locations
(`audit_ws/<dataset>/`).

```bash
PYTHON=/path/to/env/bin/python bash run_reference_audits.sh
# benchmark batch under a working directory instead of audit_ws:
PYTHON=/path/to/env/bin/python KEEP_OUTPUT=0 OUT=scratch/reference_audits \
    bash run_reference_audits.sh
```

The script needs bash 5.1 or newer. Its peak-memory defaults and worker caps are measured values; adjust
them for another GPU or dataset set.

A full run writes `index.html` and `<dataset>_alignment.json` under `audit_ws/<dataset>/`. Reference
audits also support a partial run: set `data.subject` and the matching `data.take`, `data.trial` or
`data.task`. Reference configs also accept `run.jobs` and `run.serve`. If data is elsewhere, change
`data.dir` (reference) or `paths.<dataset>` (L/R).

## Reconstruct

```bash
python src/reconstruct.py audit_ws/hgom/hgom_alignment.json --list
python src/reconstruct.py audit_ws/hgom/hgom_alignment.json DATA_DIR P02/S01 --out P02_S01.csv
```

The output is one table on the reference frames; resampling stays inside each segment and leaves
missing frames empty. The correction is
`t' = t - offset_ms / 1000 - rate_ppm * 1e-6 * (t - centre_s)` (positive offset means the sensor is
late). Read the alignment file's `coverage` and `caveats` before use.

## Outputs

```text
audit_ws/<dataset>/
├── index.html
├── <take>.html, <take>_search.html     # reference audits
├── training.html, calibration.html     # learned L/R audits
├── <dataset>_alignment.json
├── config.yaml
├── model/, report.md, *.csv            # learned L/R audits
└── plotly.min.js
```

Open `index.html` in a browser; the pages work offline.

## How it works

- **Reference**: breakpoint search, then one offset and one rate per segment by multichannel NCC, with
  native-grid cubic reference queries. Paired NCC/RMS and quality flags are reported separately from
  the decision scores; Newton, treadmill and walkway checks validate the result.
- **L/R**: a shared encoder scores the two feet, a bounded search proposes the correction, and
  calibrated heads report `P(desync)`. The model is trained on reference-corrected datasets and frozen
  for inference.

Details: [`doc/audit_note/`](doc/audit_note/).

## Layout

```text
cfg/                     one config per audit + train_lr.yaml
run_reference_audits.sh  GPU-memory-budgeted concurrent reference audits
src/run_audit.py         single audit entry
src/audits/              dataset-specific readers, fitting, pages, reports
src/audit_core/          shared fitting, signals, reporting, pages, alignment files
src/train_lr.py          shared L/R model entry
src/lr_train/            corpus, training, calibration
src/report_plot/         report figures and their HTML index
src/reconstruct.py       standalone reconstruction
src/tests/               tests
doc/audit_note/          per-dataset and method notes
```

## Tests

```bash
AUDIT_DEVICE=cpu python -m pytest src/tests -q
AUDIT_DEVICE=cpu python src/tests/test_reconstruct.py
```

CUDA and MPS test selection is in [`src/tests/README.md`](src/tests/README.md). GPU-only tests skip without
CUDA; on Apple Silicon, use `AUDIT_DEVICE=mps` for the float32 Metal path or `AUDIT_DEVICE=cpu` for the exact
NumPy baseline.

## Docs

- Per-dataset scope, clocks, evidence and limitations: [`doc/audit_note/dataset/`](doc/audit_note/dataset/)
- Reporting metrics, reference interpolation, acceleration signals:
  [`reporting_metrics.md`](doc/audit_note/reporting_metrics.md),
  [`reference_interpolation.md`](doc/audit_note/reference_interpolation.md),
  [`insole_acc_signals.md`](doc/audit_note/insole_acc_signals.md)
- Published OpenGo dataset survey: [`doc/paper/opengo_dataset/index.html`](doc/paper/opengo_dataset/index.html)

The detailed audit notes are in Chinese.

## Extending

1. Add `src/audits/<dataset>/` with its `run.py` and modules; register it in `src/audits/__init__.py`.
2. Add `cfg/audit_<dataset>.yaml` with every setting.
3. If readers, grids or alignment fields change, update `src/reconstruct.py` and run its test.

## Data and citation

The source datasets are published by their original authors under their own licenses. If you use this
code or the alignment files, cite the paper accompanying this repository.

## Tooling

Claude Code was driven by DeepSeek models. No Anthropic models were used.
