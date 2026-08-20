# Figure 4 reproduction notebooks

These notebooks rebuild Figure 4 from the paper using the checkpoints and clean
held-out data produced in this repository. Each notebook owns one panel so that
expensive evaluations can be run and checked incrementally.

## Current scope

The completed benchmark matrix contains 75 JacobianODE runs: five model
initializations for each of five systems and three observation-noise levels. It
does **not** yet contain the corresponding NeuralODE matrix. Consequently, the
notebooks plot JacobianODE results and analytical ground truth only; they do not
copy the paper's NeuralODE values or invent missing results. The weighted-local-
linear estimator is available in `JacobianODE.jacobians.analysis`, but it is not
included in these network-focused panels by default.

The figure follows the paper's representative systems:

- A, C, E, G: Lorenz
- B, D, F, H: 64-dimensional Lorenz-96

All quantitative panels evaluate the eight clean trajectories generated with
seed 43. Error bars and Lyapunov bands are computed over the five network
initializations.

## Running

Start Jupyter from the repository root after activating `.venv`. Panels C–H,
especially the 64-dimensional Jacobian and Lyapunov panels, should be run in a
scheduled GPU allocation.

Evaluation caches are written incrementally beneath:

`outputs/autonomous_benchmark/evaluation/figure4/cache/`

Each panel is saved as PNG and SVG beneath:

`outputs/autonomous_benchmark/evaluation/figure4/panels/`

Run notebooks `01` through `08`, then run `09_assemble_figure4.ipynb` to create
the two-by-four summary figure. Set `FORCE = True` in a quantitative notebook to
discard its cached measurements and recompute them.

Panels A and B default to the 5%-noise, seed-0 network for an uncluttered
state-space illustration. Those choices are exposed at the top of each notebook.
