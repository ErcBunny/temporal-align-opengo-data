"""Castellaz ADL: independent per-foot insole/MVN and ForceShoe/MVN timing after author synchronization.

The published resampling, one-based initial crop and linearly varying terminal shift define
before, on the 100 Hz ForceShoe clock; Moticon rows sit on the native 100 Hz timestamp grid with
missing rows kept as NaN frames. Left-foot force synchronizes both insoles; summed left
ForceShoe acceleration synchronizes MVN. Two pairs per foot are then fitted independently to the
author-synchronized MVN foot, both on |acc| and |angular velocity|:

- Moticon insole, at UnderPressure's heel-to-toe sole point;
- posterior ForceShoe IMU, at pHeelCenter extended along jAnkle -> pHeelCenter.

Both reference points are the record's own MVNX pos_b offsets. The two insole feet are reconciled after
selection (pipeline.reaccept_groups()); ForceShoe pairs are not paired with each other. ForceShoe is no longer a fixed
reference for timing; its residual correction is applied to its columns. Newton checks for both
force streams and a per-foot insole-vs-ForceShoe force check validate the result. Force never
selects a timing correction. MVN is an inertial model, not optical ground truth. Page curves are
decimated for display only (display.max_points); fitting and reports use every frame.

Reading order: settings, data, author_sync, signals, fit, metrics, results, pages, report, run.
"""
