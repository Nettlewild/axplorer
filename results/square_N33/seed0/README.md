# Square-free graph experiment — N=33

## Experimental configuration

- Environment: square
- Number of vertices: 33
- Run label: seed0
- Completed epochs: 2000
- Cluster: Jean Zay
- GPU: NVIDIA H100
- Encoding: adjacency
- Pow2base: 4
- Max length: 134

## Results

- metrics.csv contains the evolution of the metrics across epochs.
- run_state.json contains the final experiment counters.

Epoch 0 corresponds to the initial population.

## Analysis

From the repository root, run:

    python plot_metrics.py Jean-Zay results/square_N33/seed0

This experiment contains a single seed.
