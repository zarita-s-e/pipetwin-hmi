# PipeTwin-450 // Real-Time Digital Shadow HMI & What-If Forecaster

Live static deployment: **https://zarita-s-e.github.io/pipetwin-hmi/**

## Architecture

This site runs **100% client-side in the browser** with zero backend server:

- **Hydraulics & Linepack Surrogates (`onnxruntime-web` WASM):** Single-threaded SIMD WebAssembly execution of the frozen PipeTwin-450 v2.3 ONNX models across dynamic horizons (`1..168 h` / 7 days).
- **Temporal Boundary Thermal Forecaster:** Pure-JavaScript port of the 371h-prior **Saharan Two-Scale 3-State Kalman Forecaster** with strictly causal `[0..t0]` Bayesian MAP + Empirical-Bayes online refitting and 90% prediction bands.
- **API Transparent Shim (`static-engine.js`):** Intercepts `/api/init`, `/api/health`, `/api/models`, `/api/model/{id}`, `/api/thermal_preview`, and `/api/forecast` directly in `window.fetch`.

## Features

- **Digital Shadow P&ID Mimic (ISA-101):** 11 block-valve / pressure-transmitter stations (`BV-01/PT-001` .. `BV-11/PT-011`) along the 450.085 km buried trunkline, inlet/outlet boundary telemetry (`FT-001/TT-001` in blue, `FT-002/TT-002` in orange), and interactive station Faceplates.
- **Causal Replay & 14-Day Trailing View:** Boots at `2027-01-15 00:00 UTC` with strict causal masking past the active cursor, interactive pan/zoom (`Reset Zoom` / `14d Live`), and right-pegged physical calibration timeseries (`Roughness`, `Kc`, `Drift`).
- **Forecast Regime Builder (`1..168 h`):** Draggable breakpoint editor, 1-click operational presets (`Steady Hold`, `Linepack`, `Draft`, `Ramp Down/Up`, `Shut-In`), MAOP / Min-Delivery guardrail breach detection, and Settings overrides (`Baseline 371`, custom `theta`, thermal refit ESS).

## Available Surrogate Models (921h Blind Test)

| Model ID | Architecture | MAE (bar) | RMSE (bar) | R2 |
|---|---|---:|---:|---:|
| `pi_lstm` | PipeTwin-450 PI-LSTM v2.3 (Default) | 0.047261 | 0.069194 | 0.999619 |
| `pi_gru` | PipeTwin-450 PI-GRU v2.3 | 0.047391 | 0.068374 | 0.999628 |
| `fno_film` | PipeTwin-450 FNO-FiLM v2.3 | 0.059288 | 0.082799 | 0.999454 |
| `transformer` | PipeTwin-450 Transformer v2.3 | 0.047462 | 0.069108 | 0.999620 |
