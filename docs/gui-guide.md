# GUI guide

Start the desktop interface from the repository root:

```bash
python main.py
```

## Main views

1. **Case setup & 2D/3D single run** (`layout` / `result`):
   - Configure domain dimensions (`L`, `H`, `Lz`), topology (`Gyroid` / `Diamond`), cell size `L_cell`, wall thickness `t`, fluid sides A/B (`Air`, `Water`, `sCO2`, `CO2`), inlet boundary conditions, and grid counts.
   - Enter the total cell count for each axis of the primary grid. Full-face 2D cases and standard 3D cases use uniform cells. In 2D, partial ports split the grid at the opening edges. A 3D study with fixed port segments splits only the X axis. Neither option adds cells.
   - Run preflight and start full 2D or 3D solves via the background worker process, with pause (checkpoint), cancel, and resume support. The 2D Richardson check uses a separate grid with twice as many cells on each axis.
   - Inspect 2D contour plots and interactive 3D PyVista volume views (`Ta`, `Tb`, `Ts`, `P`, velocity magnitude, design fields), plus coordinate probing and PNG/HDF5/CSV export.
2. **Quick Design** (`qd`):
   - Fast lumped/1D-coupled sizing over `(L_cell, t, L_x, L_y, L_z)` under duty and pressure-drop constraints, with optional 3D verification.
3. **Bayesian Optimization** (`opt` / `pareto`):
   - Multi-condition continuous and parametric optimization over Pareto fronts (heat transfer vs. pressure drop / mass), automatic fine-grid checking, checkpoint resume, and nTop CSV field export.

## Files and user storage

- Load/Save case JSONs, saved HDF5 results, checkpoints, and user presets via the left navigation rail.
- Workspaces (`A`, `B`, `C`) persist independent session drafts in the platform user-config directory.
- Appearance settings (theme, density, colormaps, temperature display unit `K`/`°C`) live in the settings popover (`More`).
