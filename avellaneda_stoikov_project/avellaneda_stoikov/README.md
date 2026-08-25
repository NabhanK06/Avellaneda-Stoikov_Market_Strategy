# Avellaneda-Stoikov Market Making Simulation

## Structure
- `src/price_process.py`  - mid-price path simulators (ABM, GBM)
- `src/market_maker.py`   - AS quoting formulas + naive baseline
- `src/simulator.py`      - discrete-time event loop / fill simulation
- `src/metrics.py`        - P&L / risk summary statistics
- `src/plotting.py`       - matplotlib helpers
- `notebooks/Avellaneda_Stoikov_Simulation.ipynb` - main report (run this)
- `outputs/figures/`      - exported PNGs of all charts

## Running
From the `notebooks/` folder:
    jupyter notebook Avellaneda_Stoikov_Simulation.ipynb
(requires numpy, pandas, matplotlib; the notebook adds `../src` to sys.path)
