# Physics Lab

Download the repository and open [3d/index.html](3d/index.html) locally in a modern desktop browser. The demos run offline. All reference trajectories come from simulation.

| Open locally | What to try |
| --- | --- |
| [3D lookahead](3d/visor.html) | Pick one of 72 scenes, change the push, switch between estimated and fixed properties, then reveal the outcome. The forecasts were computed at the start of the trial. |
| [Video tracking](3d/vision.html) | Start with the synthetic video or load a clip. The optional camera requires permission. Color tracking predicts 2D pixel motion and can lose objects or miss sudden turns. |
| [Panda](3d/robot.html) | Compare a predicted arm and box trajectory with the recorded simulation. The 12 selected clips illustrate the existing v0.9 model. They do not measure aggregate performance. |
| [1D lab](1d/) | Explore mass, damping and stiffness estimates, probe measurements and target transfer. |

## Evidence and limits

The 3D estimator learns mass and friction from 24,000 simulated calibration pushes on a 1D guide. Both the prediction and reference use MuJoCo with the same contact model. Across 360 trials, the mean final position error averaged over both bodies was 14.8 mm with estimated properties and 214.4 mm with fixed properties. The worst individual trial reached 543.5 mm. Force choices depend on the estimates. See [audit](3d/qa.json) and [limitations and scenario checks](3d/metrics.json).

The demos have no connection to physical robot actuators. Live depth, headset registration and real hardware performance remain untested.

## Recheck the snapshot

From the 3d directory, run `python audit.py` with NumPy and `node tests/check_tracker.cjs` with Node.js. The audit regenerates qa.json. To regenerate the 3D simulation, use Python with NumPy, scikit-learn and MuJoCo and run `python generate.py` in a scratch copy. This rewrites data.js and metrics.json.

The Panda viewer includes exported trajectories. Re-export requires local v0.9 data in `datasets/wm_v1.npz` and weights in `checkpoints/wm_big_onestep/model.pt`. These are excluded from Git. From 3d with the robotics environment active, the original export used the following command for the trusted local checkpoint and its TorchVersion metadata.

```sh
python -c "import torch,runpy; torch.serialization.add_safe_globals([torch.torch_version.TorchVersion]); runpy.run_path('export_panda.py',run_name='__main__')" ../..
```

The bundled Three.js library has its [own license](3d/LICENSE-three.txt).
