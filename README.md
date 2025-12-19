# WorldQuant alpha demos

Minimal notes for the two scripts in this folder.

## What you get
- `Alpha_gen_2.py`: lightweight runner computing a subset of published Alpha#1-10 signals on OHLCV data.
- `alpha_gen.py`: autonomous alpha search engine that generates expressions, applies WorldQuant-like settings, and reports survivors.

## Quick start
1) Install deps: `pip install numpy pandas scipy`.
2) Prepare `market_data.csv` with at least: `date, open, high, low, close, volume` (optionally `vwap`, `symbol` for panel). Returns are derived inside the scripts.
3) Run baseline alphas (fast): `python Alpha_gen_2.py market_data.csv` → saves `alpha_outputs.csv`.
4) Run search engine: `python alpha_gen.py` (reads `market_data.csv`, ~400 trials by default) → writes survivors to `alpha_survivors.txt` if any pass thresholds.

## Data expectations
- Dates: column named `date` parseable by pandas; sorted ascending is best.
- Prices: `open, high, low, close`; volumes: `volume`; optional `vwap` for more accurate value traded.
- Panel data: add `symbol` column; engine auto-groupbys per symbol and neutralizes per date.

## Outputs
- `Alpha_gen_2.py`: `alpha_outputs.csv` with base OHLCV plus selected `alpha00X` columns.
- `alpha_gen.py`: console summary of survivor alphas and `alpha_survivors.txt` with expressions, settings, metrics.

## Tuning knobs
- Threshold strictness: change `threshold_level` to `STRICT`/`RELAXED` in `alpha_gen.py` main.
- Search breadth: adjust `trials` and `target_survivors` passed to `engine.search()`.
- Settings grid: edit `generate_focus_settings` to bias toward decays, truncations, neutralizations you prefer.

## Notes
- Both scripts forward/backward-fill missing values and clip infs to zero.
- Tune thresholds or trials in `alpha_gen.py` if you get no survivors.
