"""WHIP published 30 Hz action archives: independent acc/gyro NCC timing per foot.

Leg, Foot and ToeBase define a right-handed frame at ToeBase, with x forward and
z toward the knee in their plane. The acceleration reference uses
P = ToeBase + R @ omc.foot_offset_m (default (-0.035, 0, -0.035) metres); the frame's angular-speed magnitude
supplies the second channel. The shared audit_core fits residual offset/rate and
breakpoints, reconciles the two feet after selection, and builds the index, take plots, search pages and alignment file.
The held-out Newton check compares the two individually moved foot forces with
published Hips g+a_y on common frames. Hips is a CoM proxy; one nominal ratio
scales display only, without measured body mass. Other external contacts bypass
the insoles. Force and Hips never select a correction; other wearables are outside scope.

Reading order: settings, data, signals, fit, metrics, results, pages, report; run
is dispatched by src/run_audit.py. Paired reporting and candidate decisions use
separate support; the shared pipeline compares candidates on common samples.
"""
