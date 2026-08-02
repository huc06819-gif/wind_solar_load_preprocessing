# Model provenance

This project was independently assembled from three read-only local model baselines:

- `wind-cf-v02-nrel-main`: historical turbine-class selection, air-density correction, mapped and smoothed NREL tabulated power curve.
- `solar_power_cf` v0.2: fixed ex-ante PV archetype, hourly ERA5 radiation semantics, Perez/Martin–Ruiz/NOCT-SAM/PVWatts equation chain, and a 14% PVWatts aggregate system loss excluding inverter efficiency. The 2020 Q1 EIA-930/EIA-860 validation produced a -1.00% energy bias on 18 balancing authorities with reliable observed-capacity coverage.
- load-field `baseline/v0.1`: county-constrained sparse disaggregation, fractional LandScan population weights, strict one-year population lag, conservation checks.

The original directories are not imported or modified at runtime. Their principles are organized here behind one canonical time/grid interface.
