"""The shared L/R model trainer: corpus, encoder training and calibrated P(desync) heads.

`src/train_lr.py` is the entrance; it reads each audited dataset's alignment file and raw data root from
`cfg/train_lr.yaml`, builds the positive corpus (`corpus`), trains the time-resolved MoCo v3 encoder (`train`) and
fits/evaluates the two heads (`calibrate`). The inference audits (ImbalanSense, GaitVibe, Wipperman) only consume
the resulting model bundle; they never train it.
"""
