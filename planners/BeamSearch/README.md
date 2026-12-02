# Beam-search MPC

At each 0.1 s control step, sample actions for every retained path, predict the next state for each child, and keep the lowest discounted cumulative costs. After the full horizon, apply only the first command of the best path. Replan from the latest measurements.

There is no fixed action grid. Every parent offers hover and, when there are at least three children, a repeat of its previous command. Other children are sampled continuously inside the same thrust and body-rate bounds as Planner. A configurable fraction instead samples small perturbations around the previous command, clipped to the same bounds. The planner reuses Planner’s Q, R, T and U cost and starts 1 m above the floor.

## Viewer

Use the same Python environment and simulation dependencies as [Planner](../RandomShooting/README.md). Run from the repository root.

```bash
PYTHONPATH=src python -m planners.BeamSearch.visualize --model simple
```

Use `--width` for the number of paths kept, `--samples` for the number of actions per parent, and `--horizon` for the number of control steps. `--local-fraction` changes the mix of local and full-range draws. The viewer supports all three checkpoints and runs until floor contact or closure unless you supply `--duration`.

The default is the short-horizon finalist from the SimpleModel sweep: width 8, 32 children per path, five steps, γ = 0.98, and a local sampling fraction of 0.5.

## Evaluate

```bash
PYTHONPATH=src python -m planners.BeamSearch.evaluate
```

The learned-model sweep tries beam widths 2, 8, and 16, branching factors 8, 16, and 32, and horizons of 5, 10, 20, and 50 steps. At the best shape it also compares three discounts and three local-sampling fractions. Screening ranks settings by number of failures, then mean realized stage cost on two isolated joint disturbances and two random starts. The screening winner and best beam among horizons of at most 10 steps are compared with fixed hover and the existing random-shooting planner on 16 new random starts with a 10-second cap.

The exact-MuJoCo check forks the full simulator integration state for each child. It tests three smaller beam configurations on the isolated joint disturbances, alongside fixed hover and a 64-candidate random-shooting diagnostic. These exact-model tests use a separate compute budget from the learned-model benchmark.

Results and figures are written to `planners/BeamSearch/runs/sweep/`. Use `--part learned` or `--part oracle` to run a single part.
