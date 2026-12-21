# Documentation map

- [First run & native build](first-run.md) — environment setup, native extension build, and CLI examples.
- [GUI guide](gui-guide.md) — single-case 2D/3D runs, Quick Design, Bayesian optimization, and result export.
- [Architecture](architecture.md) — three public stages, four native images, and Python/C++ layer boundaries.
- [API contracts](api-contracts.md) — stable stateless JSON API (`tm1.api`), JSON Schemas, units, and MCP/agent integration.
- [Native stages](native-stages.md) — nanobind extension interfaces and ABI rules.
- [Unified solver](unified-solver.md) — steady single-phase SIMPLE, model-h, temperature, and T-SOU formulation.
- [Numerical contracts](numerical-contracts.md) — grids, applicability bounds, qualification, multi-fidelity design, and physical invariants.
- [Capabilities](capabilities.md) — supported physics, fluids, topologies, and known limits.
- [Model resources](model-resources.md) — correlations, fitted surrogate tables, and calibration sources.
- [Data catalog](data-catalog.md) — local raw experimental data layout under `data/raw_data/`.
- [Extending TM1](extending.md) — adding fluids, Nu closures, topologies, custom ports, C++ tests, or GUI panels.
- [Verification](verification.md) — local lint, pytest suites, C++ unit tests, and CI checks.
