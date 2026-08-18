# JacobianODE Observatory

A dependency-free, local-first website for exploring JacobianODE job outputs.

## Start it

From the repository root:

```bash
python visualizer/serve.py --open
```

The server refreshes metrics from
`outputs/autonomous_benchmark/training/jacobianode` and serves the site at
<http://127.0.0.1:8765>. Everything stays on your machine.

If your outputs live elsewhere:

```bash
python visualizer/serve.py --outputs /path/to/training/jacobianode --open
```

The page updates its data index every 30 seconds while the server is running.
Use `--watch 0` to disable that, or run the exporter directly:

```bash
python visualizer/export_runs.py --outputs /path/to/training/jacobianode
```

## What is included

- Overview of run completion, validation loss, Jacobian R², and benchmark coverage
- System/noise matrix with seed-level run details
- Run comparison and the C1/C2/C3 physics-informed selection criteria
- Interactive trajectory, phase-portrait, local Jacobian-error, and Lyapunov-spectrum views
- JSON and folder import, browser-local snapshots, and an evaluation-array schema

W&B `wandb-summary.json` files are indexed automatically. Trajectory and
Jacobian panels use clearly labelled preview traces until an evaluation bundle
supplies `trajectories`, `jacobianSamples`, and `spectra` arrays. The Data &
schema page documents those optional fields.
