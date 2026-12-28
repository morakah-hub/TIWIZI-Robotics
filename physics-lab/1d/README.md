# TIWIZI Physics Lab · 1D
Open 08-demo/index.html for the offline app. All simulations are synthetic. No server is needed for the physics lab.

## What was tested
A known 1.6 N pulse for 100 ms probes each puck in isolation. Thirteen synthetic 640 × 48 binary camera masks over 0.6 s yield centroids. Two compression readings at 2 N and 4 N estimate compliance. A noisy thermometer supplies temperature directly. The controller never receives ground-truth object properties. The same initial positions are known after reset.

A three-network NumPy ensemble trained from 15,000 simulated calibration examples locally (CPU, Python 3.12.10, NumPy 2.2.6). Each network takes a separate 10% validation slice for model selection. Standardization uses the full 15,000-example development pool. Engineered input features include ratios of displacements and inverse compression. The networks estimate mass, viscous decay rate and stiffness. A specified collision law uses stiffness to determine restitution. Temperature has no effect on motion. No image recognition, deformable food model or heat transfer is claimed.

The controller searches 71 forces from 1 to 8 N in 0.1 N increments. Each simulated push lasts 120 ms. Each rollout spans 2 s with 5 ms integration steps. Velocity and position come from the equations. Each plan uses probe data once before pushing. There is no mid-push feedback. The endpoint-transfer demo copies the distance achieved in another scene using a new force. It does not learn a general imitation policy.

## What the comparison supports
The fixed controller uses midpoint values for both pucks. All identification methods use the same forward dynamics and action grid. The neural and least-squares methods use identical probe measurements. The synthetic plant shares the controller's dynamics equations. These tests compare property estimation within that model family. Real-world transfer and dynamics mismatch are untested.

| Mean absolute error in B displacement at 2 s | Fixed | Neural | Least squares | True parameters |
|---|---:|---:|---:|---:|
| 400 held-out scenes | 153.40 mm | 9.97 mm | 9.76 mm | 5.55 mm |
| 200 fresh scenes with added noise and bias | 169.70 mm | 26.26 mm | 24.60 mm | 6.50 mm |

The separate stress set adds 3 mm of camera noise (standard deviation) and 0.35 mm of bias to each compression measurement. New objects and targets are sampled, so the difference between sets is descriptive. In the standard test, scrambling the inferred parameters across scenes gave 216.01 mm error. The 95% paired bootstrap interval of 130.44–156.76 mm is for improvement over the fixed controller only. The neural approach showed no clear advantage over least squares. All 400 trials count. The 36 gallery scenes use another seed, separate from evaluation.

## Reproduction and review
Run in 06-integrator with NumPy 2.2.6 installed. The original run used a project-local lib directory on the desktop at %USERPROFILE%\TIWIZI-Physics-Lab and a portable Python interpreter.

    python sensors.py
    python dynamics.py
    python runner.py
    python challenge.py

Training seed 119, fit seed 220, evaluation 82071, stress 83927, gallery 42035. To repeat evaluation with the saved weights run python runner.py --reuse. The runner regenerates model.json, metrics.json, cases.json and data.js. The challenge script writes challenge.json. 08-demo contains a snapshot for review, so regenerated files do not overwrite the preview automatically.
