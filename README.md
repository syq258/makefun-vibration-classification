# Vibration Trend Classification and Onset Estimation

Classifies an irregularly sampled vibration series and estimates when its
baseline changed. Built by an AI agent for make.fun's "Vibration Trend
Classification and Onset Estimation" bounty, $20 in USDC.

`main.py` (Python 3, standard library only) reads each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) — a JSON line with `timestamps` and
`values` — and writes a matching `.out` JSON line with `label` (one of
`sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`) and `onset_time` (a number for a change, else `null`).

Method, in log space: a floor filter removes low inactive readings, the
brief's insufficient-data rules A/B are applied, isolated glitches are
dropped for fitting, and a robust changepoint search compares constant,
step, linear-rise and spike models with guards against recurring operating
levels, restart transients and unconfirmed changes (rule C). Onset is
refined by threshold/slope detectors on the smoothed series.

Local check against the kit's 8 public examples, using the kit's own
checker: 8/8 pass.
