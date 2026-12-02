"""v0.9: a learned dynamics model ("world model") of the torque-actuated Panda and the box it handles.

    state.py     the 33-number state and 8-number action, packing from / unpacking to MuJoCo
    collect.py   data collection (exploration and pick-and-place episodes) -> datasets/*.npz
    model.py     ensemble MLP that predicts the 20 ms state change, with normalization
    train.py     training (one-step and multi-step loss), --device auto|cpu|cuda
    evaluate.py  one-step and open-loop rollout errors up to 3 s, plots
    render.py    3-D "ghost" video: the model's imagination drawn over the real run
    mppi.py      sampling-based MPC that plans with the learned model (controller type learned_mppi)

Design and results: docs/research/v0.9-design.md, docs/research/v0.9-results.md.
"""
