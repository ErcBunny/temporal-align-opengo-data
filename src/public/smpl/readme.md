# SMPL model

Rebuilding joints and meshes from SMPL parameters (pose, shape, translation, gender) needs the SMPL model files, e.g. for the whole-body centre of mass by de Leva's segmental method (`src/audits/prism/smpl.py`). The license does not allow the files in this repository: register and download them yourself.

## Download

1. Register and sign in at the [SMPL website](https://smpl.is.tue.mpg.de/). The model is for non-commercial research and education only; downloading it means accepting the [license](https://smpl.is.tue.mpg.de/modellicense.html).
2. On [Downloads](https://smpl.is.tue.mpg.de/download.php), under **SMPL for Python Users**, take **Download version 1.1.0 for Python 2.7 (female/male/neutral, 300 shape PCs)**: `SMPL_python_v.1.1.0.zip`.

This package is all that is needed. v1.0.0 has no neutral model; the Julia, Maya, Unity, Blender and Unreal versions, the DMPLs and the UV map are not used. "Python 2.7" refers only to the bundled sample code; the model files work in Python 3.

## Layout

Unzip into `SMPL_python_v1.1.0/` in this directory (the archive's top level is `smpl/`):

```bash
unzip SMPL_python_v.1.1.0.zip -d src/public/smpl/SMPL_python_v1.1.0
```

The result:

```
src/public/smpl/
├── readme.md
└── SMPL_python_v1.1.0/            # in .gitignore: do not commit
    └── smpl/
        ├── models/
        │   ├── basicmodel_m_lbs_10_207_0_v1.1.0.pkl
        │   ├── basicmodel_f_lbs_10_207_0_v1.1.0.pkl
        │   └── basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl
        └── smpl_webuser/          # the official Python 2.7 sample code, not used
```

The PRISM audit (`src/audits/prism/smpl.py`) reads the models from this path (`data.smpl_dir` in `cfg/audit_prism.yaml`); keep the file names as they are. The file is chosen by the parameters' gender (`male` / `female` / `neutral`). The PRISM audit needs the male and female files: without them its Newton check leaves out the de Leva centre of mass and uses only the pelvis vertex.

## Usage

The code needs neither `smplx` nor `chumpy`: the `shapedirs` in the `.pkl` is a chumpy object, whose array is taken out while unpickling through a stand-in class; the other fields are numpy / scipy.

```python
import sys
sys.path.insert(0, 'src')
from audits.prism import smpl

model_dir = 'src/public/smpl/SMPL_python_v1.1.0/smpl/models'
# poses (F, 72) axis-angle, the first 3 the root orientation; betas (10,) or constant (F, 10); trans (F, 3)
params = {'poses': poses, 'betas': betas, 'trans': trans, 'gender': 'male'}  # optionally root_offset (3,)
joints, verts = smpl.smpl_forward(params, model_dir, vertex_idx=[3021])      # (F, 24, 3), (F, 1, 3)
com = smpl.centre_of_mass(params, model_dir)                                 # (F, 3)
```

`centre_of_mass` supports `male` and `female` only: de Leva's parameters are per sex, with no neutral set.

## For `smplx` / aitviewer (optional)

`smplx` and the tools built on it (e.g. aitviewer) expect file names like `<model dir>/smpl/SMPL_{MALE,FEMALE,NEUTRAL}.pkl`, and unpickling the `.pkl` needs an importable chumpy (which often fails to install with recent numpy). If needed, make a separate directory of symlinks or converted files and leave the original files untouched:

```bash
mkdir -p src/public/smpl/smplx_models/smpl
cd src/public/smpl/smplx_models/smpl
ln -s ../../SMPL_python_v1.1.0/smpl/models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl SMPL_MALE.pkl
ln -s ../../SMPL_python_v1.1.0/smpl/models/basicmodel_f_lbs_10_207_0_v1.1.0.pkl SMPL_FEMALE.pkl
ln -s ../../SMPL_python_v1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl SMPL_NEUTRAL.pkl
```

Without chumpy, first convert the `.pkl` files to versions free of chumpy objects (`tools/clean_ch.py` in the `smplx` repository) and link to those instead. `smplx_models/` is in `.gitignore` too: do not commit it.
