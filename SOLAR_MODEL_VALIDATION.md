# Solar model v0.2 validation

The integrated solar module uses fixed ex-ante equipment parameters and a 14%
PVWatts aggregate system loss. Inverter conversion efficiency is calculated
separately. Target-period averages and observed generation are not runtime
model inputs.

The production configuration was evaluated over 2020 Q1 using EIA-930 hourly
solar generation and EIA-860 operating PV capacity and locations.

| Validation metric | v0.2 result |
|---|---:|
| All 35 BA daylight correlation | 0.9516 |
| All 35 BA daylight NRMSE / capacity | 14.34% |
| All 35 BA daily-energy correlation | 0.7462 |
| Coverage-reliable 18 BA energy bias | **-1.00%** |
| Coverage-reliable 18 BA capacity-weighted daylight correlation | 0.8900 |

The magnitude subset contains 18 balancing authorities whose EIA-930 observed
99th percentile is 0.8–1.25 times EIA-860 PV capacity. This coverage screen is
required because EIA-930 solar reporting is incomplete in several regions. The
35-BA aggregate is used primarily for timing and curve-shape assessment.

The deliverable represents an ERA5-driven physical resource field. It does not
use the Gaussian-diffusion plant-network product as a runtime input.
