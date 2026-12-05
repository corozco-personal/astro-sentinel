# Analysis utilities

These modules provide calculations that scientific pipelines and the dashboard can reuse.

- [Bayesian mass inference](bayesian_mcmc.py) and [Roche lobe geometry](roche_analyzer.py).
- [Statistical correction](statistical_corrector.py) and [kinematic diagnostics](kinematic_kick.py).
- [Orbital neighborhood](orbit_analyzer.py), which queries nearby sources and constructs an illustrative orbit for the dashboard.

Each pipeline selects the calculations it needs for a target. [Methods and references](../../../docs/methods/README.md)
