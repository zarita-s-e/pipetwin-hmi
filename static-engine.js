/* PipeTwin 921h Real-Time HMI - Client-Side Static ONNX Runtime Web & Kalman Engine
 * Drop-in fetch interceptor emulating pipetwin-hmi/server.py for static hosting.
 */
(function (root) {
  'use strict';

  const CELSIUS_TO_KELVIN = 273.15;
  const OMEGA_24H = (2.0 * Math.PI) / 24.0;
  const OMEGA_12H = (4.0 * Math.PI) / 24.0;
  const DEFAULT_Z_CRIT_90 = 1.6448536269514722;
  const MAX_REFIT_CACHE = 256;

  const nativeFetch = typeof root.fetch === 'function' ? root.fetch.bind(root) : null;

  function configureOrtEnv() {
    const ortLib = root.ort;
    if (ortLib && ortLib.env && ortLib.env.wasm) {
      ortLib.env.wasm.numThreads = 1;
      ortLib.env.wasm.simd = true;
      ortLib.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
    }
  }
  configureOrtEnv();

  // =========================================================================
  // Numeric & Math Utilities
  // =========================================================================
  function roundN(val, decimals) {
    const factor = Math.pow(10, decimals);
    return Math.round((Number(val) + Number.EPSILON * Math.sign(val || 0)) * factor) / factor;
  }

  function round2(val) {
    return Math.round(Number(val) * 100) / 100;
  }

  function round4(val) {
    return Math.round(Number(val) * 10000) / 10000;
  }

  function round5(val) {
    return Math.round(Number(val) * 100000) / 100000;
  }

  function clamp(val, lo, hi) {
    return val < lo ? lo : (val > hi ? hi : val);
  }

  function popVariance(arr) {
    const n = arr.length;
    if (n === 0) return 0.0;
    let sum = 0.0;
    for (let i = 0; i < n; i++) sum += arr[i];
    const mean = sum / n;
    let sq = 0.0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      sq += d * d;
    }
    return sq / n;
  }

  function causalTrapezoidalQuad(arr) {
    const n = arr.length;
    const out = new Float64Array(n);
    if (n === 0) return out;
    out[0] = Number(arr[0]);
    for (let m = 1; m < n; m++) {
      out[m] = 0.5 * (Number(arr[m - 1]) + Number(arr[m]));
    }
    return out;
  }

  function precomputeBvInterpWeights(xKmArr, bvXKmArr) {
    const nx = xKmArr.length;
    const nbv = bvXKmArr.length;
    const xMin = Number(xKmArr[0]);
    const xMax = Number(xKmArr[nx - 1]);
    const idxLo = new Int32Array(nbv);
    const idxHi = new Int32Array(nbv);
    const alpha = new Float64Array(nbv);

    for (let b = 0; b < nbv; b++) {
      const bx = clamp(Number(bvXKmArr[b]), xMin, xMax);
      // np.searchsorted(x, bx, side="right")
      let lo = 0;
      let hi = nx;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (Number(xKmArr[mid]) <= bx) lo = mid + 1;
        else hi = mid;
      }
      const cHi = clamp(lo, 1, nx - 1);
      const cLo = cHi - 1;
      const denom = Number(xKmArr[cHi]) - Number(xKmArr[cLo]);
      idxHi[b] = cHi;
      idxLo[b] = cLo;
      alpha[b] = denom > 0.0 ? (bx - Number(xKmArr[cLo])) / denom : 0.0;
    }
    return { idxLo, idxHi, alpha };
  }

  function evalDiurnalHarmonics(hour, harm) {
    const c1 = harm[0];
    const s1 = harm[1];
    const c2 = harm[2];
    const s2 = harm[3];
    return (
      c1 * Math.cos(OMEGA_24H * hour) +
      s1 * Math.sin(OMEGA_24H * hour) +
      c2 * Math.cos(OMEGA_12H * hour) +
      s2 * Math.sin(OMEGA_12H * hour)
    );
  }

  // Solve 5x5 linear system A * x = b via Gaussian elimination with partial pivoting
  function solveLinear5x5(A_in, b_in) {
    const n = 5;
    const M = new Float64Array(n * (n + 1));
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        M[r * (n + 1) + c] = A_in[r * n + c];
      }
      M[r * (n + 1) + n] = b_in[r];
    }

    for (let col = 0; col < n; col++) {
      let pivotRow = col;
      let maxAbs = Math.abs(M[col * (n + 1) + col]);
      for (let r = col + 1; r < n; r++) {
        const cand = Math.abs(M[r * (n + 1) + col]);
        if (cand > maxAbs) {
          maxAbs = cand;
          pivotRow = r;
        }
      }
      if (pivotRow !== col) {
        for (let c = col; c <= n; c++) {
          const tmp = M[col * (n + 1) + c];
          M[col * (n + 1) + c] = M[pivotRow * (n + 1) + c];
          M[pivotRow * (n + 1) + c] = tmp;
        }
      }
      const diag = M[col * (n + 1) + col];
      const safeDiag = Math.abs(diag) > 1e-18 ? diag : 1e-18;
      for (let r = col + 1; r < n; r++) {
        const factor = M[r * (n + 1) + col] / safeDiag;
        if (factor === 0.0) continue;
        M[r * (n + 1) + col] = 0.0;
        for (let c = col + 1; c <= n; c++) {
          M[r * (n + 1) + c] -= factor * M[col * (n + 1) + c];
        }
      }
    }

    const x = new Float64Array(n);
    for (let r = n - 1; r >= 0; r--) {
      let acc = M[r * (n + 1) + n];
      for (let c = r + 1; c < n; c++) {
        acc -= M[r * (n + 1) + c] * x[c];
      }
      const diag = M[r * (n + 1) + r];
      x[r] = acc / (Math.abs(diag) > 1e-18 ? diag : 1e-18);
    }
    return x;
  }

  // =========================================================================
  // 3-State Kalman Thermal Context & Causal Filter
  // =========================================================================
  function makeKalmanCtxFromScalars(params) {
    const tau_syn = Math.max(Number(params.tau_syn_hr), 1.0e-6);
    const tau_loc_in = Math.max(Number(params.tau_loc_in_hr), 1.0e-6);
    const tau_loc_out = Math.max(Number(params.tau_loc_out_hr), 1.0e-6);
    const sigma_u_in = Number(params.sigma_u_in_K);
    const sigma_u_out = Number(params.sigma_u_out_K);
    const q_scale = Math.max(Number(params.kalman_q_scale), 1.0e-6);

    const phi1 = Math.exp(-1.0 / tau_loc_in);
    const phi2 = Math.exp(-1.0 / tau_loc_out);
    const u_in_stat_var = (sigma_u_in * sigma_u_in) / Math.max(1.0 - phi1 * phi1, 1.0e-9);
    const u_out_stat_var = (sigma_u_out * sigma_u_out) / Math.max(1.0 - phi2 * phi2, 1.0e-9);

    const lam_in = Number(params.lambda_in_K);
    const lam_out = Number(params.lambda_out_K);
    const r00 = Number(params.obs_noise_in_K) * Number(params.obs_noise_in_K);
    const r11 = Number(params.obs_noise_out_K) * Number(params.obs_noise_out_K);

    return {
      model_name: String(params.model_name),
      start_hour: Number(params.start_hour),
      z_crit_90: Number(params.z_crit_90),
      mu_in_K: Number(params.mu_in_K),
      mu_out_K: Number(params.mu_out_K),
      inlet_harm: [
        Number(params.inlet_harm[0]),
        Number(params.inlet_harm[1]),
        Number(params.inlet_harm[2]),
        Number(params.inlet_harm[3]),
      ],
      outlet_harm: [
        Number(params.outlet_harm[0]),
        Number(params.outlet_harm[1]),
        Number(params.outlet_harm[2]),
        Number(params.outlet_harm[3]),
      ],
      tau_syn_hr: tau_syn,
      lambda_in_K: lam_in,
      lambda_out_K: lam_out,
      tau_loc_in_hr: tau_loc_in,
      tau_loc_out_hr: tau_loc_out,
      sigma_u_in_K: sigma_u_in,
      sigma_u_out_K: sigma_u_out,
      obs_noise_in_K: Number(params.obs_noise_in_K),
      obs_noise_out_K: Number(params.obs_noise_out_K),
      kalman_q_scale: q_scale,
      u_in_stat_var,
      u_out_stat_var,
      R00: r00,
      R11: r11,
      P0: [
        q_scale * 1.0, 0.0, 0.0,
        0.0, q_scale * u_in_stat_var, 0.0,
        0.0, 0.0, q_scale * u_out_stat_var,
      ],
    };
  }

  function buildKalmanContext(thermalCfg) {
    const p = thermalCfg.params;
    return makeKalmanCtxFromScalars({
      model_name: thermalCfg.model_name || 'Saharan Two-Scale 3-State Kalman Thermal Forecaster',
      start_hour: thermalCfg.start_hour !== undefined ? thermalCfg.start_hour : 0.0,
      z_crit_90: thermalCfg.z_crit_90 !== undefined ? thermalCfg.z_crit_90 : DEFAULT_Z_CRIT_90,
      mu_in_K: p.mu_in_K,
      mu_out_K: p.mu_out_K,
      inlet_harm: p.inlet_harm,
      outlet_harm: p.outlet_harm,
      tau_syn_hr: p.tau_syn_hr,
      lambda_in_K: p.lambda_in_K,
      lambda_out_K: p.lambda_out_K,
      tau_loc_in_hr: p.tau_loc_in_hr,
      tau_loc_out_hr: p.tau_loc_out_hr,
      sigma_u_in_K: p.sigma_u_in_K,
      sigma_u_out_K: p.sigma_u_out_K,
      obs_noise_in_K: p.obs_noise_in_K,
      obs_noise_out_K: p.obs_noise_out_K,
      kalman_q_scale: p.kalman_q_scale,
    });
  }

  function kalmanDiagFQ(ctx, dtHr) {
    const dt = Math.max(Number(dtHr), 0.0);
    const phi_w = Math.exp(-dt / ctx.tau_syn_hr);
    const phi_u1 = Math.exp(-dt / ctx.tau_loc_in_hr);
    const phi_u2 = Math.exp(-dt / ctx.tau_loc_out_hr);
    const qs = ctx.kalman_q_scale;
    return {
      f0: phi_w,
      f1: phi_u1,
      f2: phi_u2,
      q0: qs * Math.max(1.0 - phi_w * phi_w, 0.0),
      q1: qs * Math.max(ctx.u_in_stat_var * (1.0 - phi_u1 * phi_u1), 0.0),
      q2: qs * Math.max(ctx.u_out_stat_var * (1.0 - phi_u2 * phi_u2), 0.0),
    };
  }

  function runKalmanFilterLastOnly(ctx, tHours, tInK, tOutK, yInRes, yOutRes) {
    const n = tHours.length;
    const lamIn = ctx.lambda_in_K;
    const lamOut = ctx.lambda_out_K;
    const r00 = ctx.R00;
    const r11 = ctx.R11;

    let y0Arr = yInRes;
    let y1Arr = yOutRes;
    if (!y0Arr || !y1Arr) {
      y0Arr = new Float64Array(n);
      y1Arr = new Float64Array(n);
      for (let k = 0; k < n; k++) {
        const ch = ctx.start_hour + tHours[k];
        y0Arr[k] = tInK[k] - (ctx.mu_in_K + evalDiurnalHarmonics(ch, ctx.inlet_harm));
        y1Arr[k] = tOutK[k] - (ctx.mu_out_K + evalDiurnalHarmonics(ch, ctx.outlet_harm));
      }
    }

    let x0 = 0.0;
    let x1 = 0.0;
    let x2 = 0.0;
    let P = new Float64Array(ctx.P0);
    let P_prev_post = new Float64Array(9);

    let uniform1h = n > 1;
    if (uniform1h) {
      for (let k = 1; k < n; k++) {
        if (tHours[k] - tHours[k - 1] !== 1.0) {
          uniform1h = false;
          break;
        }
      }
    }
    const fq1h = uniform1h ? kalmanDiagFQ(ctx, 1.0) : null;

    for (let k = 0; k < n; k++) {
      P_prev_post.set(P);

      if (k > 0) {
        const fq = uniform1h ? fq1h : kalmanDiagFQ(ctx, Math.max(tHours[k] - tHours[k - 1], 0.0));
        x0 = fq.f0 * x0;
        x1 = fq.f1 * x1;
        x2 = fq.f2 * x2;

        // P = F * P * F^T + Q (F, Q are diagonal)
        const f0 = fq.f0, f1 = fq.f1, f2 = fq.f2;
        const p00 = f0 * f0 * P[0] + fq.q0;
        const p01 = f0 * f1 * P[1];
        const p02 = f0 * f2 * P[2];
        const p11 = f1 * f1 * P[4] + fq.q1;
        const p12 = f1 * f2 * P[5];
        const p22 = f2 * f2 * P[8] + fq.q2;
        P[0] = p00; P[1] = p01; P[2] = p02;
        P[3] = p01; P[4] = p11; P[5] = p12;
        P[6] = p02; P[7] = p12; P[8] = p22;
      }

      // Innovation v = Y[k] - H * x
      const v0 = y0Arr[k] - (lamIn * x0 + x1);
      const v1 = y1Arr[k] - (lamOut * x0 + x2);

      // HP = H * P (2x3)
      const hp00 = lamIn * P[0] + P[3];
      const hp01 = lamIn * P[1] + P[4];
      const hp02 = lamIn * P[2] + P[5];
      const hp10 = lamOut * P[0] + P[6];
      const hp11 = lamOut * P[1] + P[7];
      const hp12 = lamOut * P[2] + P[8];

      // S = HP * H^T + R (2x2)
      let s00 = hp00 * lamIn + hp01 + r00;
      const s01 = hp00 * lamOut + hp02;
      const s10 = hp10 * lamIn + hp11;
      let s11 = hp10 * lamOut + hp12 + r11;
      let detS = s00 * s11 - s01 * s10;
      if (detS <= 1.0e-18) {
        s00 += 1.0e-12;
        s11 += 1.0e-12;
        detS = s00 * s11 - s01 * s10;
      }
      const invDet = 1.0 / detS;
      const is00 = s11 * invDet;
      const is01 = -s01 * invDet;
      const is10 = -s10 * invDet;
      const is11 = s00 * invDet;

      // K = P * H^T * invS = [hp0^T, hp1^T] * invS (3x2)
      const k00 = hp00 * is00 + hp10 * is10;
      const k01 = hp00 * is01 + hp10 * is11;
      const k10 = hp01 * is00 + hp11 * is10;
      const k11 = hp01 * is01 + hp11 * is11;
      const k20 = hp02 * is00 + hp12 * is10;
      const k21 = hp02 * is01 + hp12 * is11;

      x0 += k00 * v0 + k01 * v1;
      x1 += k10 * v0 + k11 * v1;
      x2 += k20 * v0 + k21 * v1;

      // Joseph form: I_KH = I3 - K * H
      const a00 = 1.0 - (k00 * lamIn + k01 * lamOut);
      const a01 = -k00;
      const a02 = -k01;
      const a10 = -(k10 * lamIn + k11 * lamOut);
      const a11 = 1.0 - k10;
      const a12 = -k11;
      const a20 = -(k20 * lamIn + k21 * lamOut);
      const a21 = -k20;
      const a22 = 1.0 - k21;

      // M = I_KH * P (3x3)
      const m00 = a00 * P[0] + a01 * P[3] + a02 * P[6];
      const m01 = a00 * P[1] + a01 * P[4] + a02 * P[7];
      const m02 = a00 * P[2] + a01 * P[5] + a02 * P[8];
      const m10 = a10 * P[0] + a11 * P[3] + a12 * P[6];
      const m11 = a10 * P[1] + a11 * P[4] + a12 * P[7];
      const m12 = a10 * P[2] + a11 * P[5] + a12 * P[8];
      const m20 = a20 * P[0] + a21 * P[3] + a22 * P[6];
      const m21 = a20 * P[1] + a21 * P[4] + a22 * P[7];
      const m22 = a20 * P[2] + a21 * P[5] + a22 * P[8];

      // P_new = M * I_KH^T + K * R * K^T, then symmetrize 0.5*(P_new + P_new^T)
      const pn00 = m00 * a00 + m01 * a01 + m02 * a02 + k00 * r00 * k00 + k01 * r11 * k01;
      const pn01 = m00 * a10 + m01 * a11 + m02 * a12 + k00 * r00 * k10 + k01 * r11 * k11;
      const pn02 = m00 * a20 + m01 * a21 + m02 * a22 + k00 * r00 * k20 + k01 * r11 * k21;
      const pn10 = m10 * a00 + m11 * a01 + m12 * a02 + k10 * r00 * k00 + k11 * r11 * k01;
      const pn11 = m10 * a10 + m11 * a11 + m12 * a12 + k10 * r00 * k10 + k11 * r11 * k11;
      const pn12 = m10 * a20 + m11 * a21 + m12 * a22 + k10 * r00 * k20 + k11 * r11 * k21;
      const pn20 = m20 * a00 + m21 * a01 + m22 * a02 + k20 * r00 * k00 + k21 * r11 * k01;
      const pn21 = m20 * a10 + m21 * a11 + m22 * a12 + k20 * r00 * k10 + k21 * r11 * k11;
      const pn22 = m20 * a20 + m21 * a21 + m22 * a22 + k20 * r00 * k20 + k21 * r11 * k21;

      const s01p = 0.5 * (pn01 + pn10);
      const s02p = 0.5 * (pn02 + pn20);
      const s12p = 0.5 * (pn12 + pn21);
      P[0] = pn00; P[1] = s01p; P[2] = s02p;
      P[3] = s01p; P[4] = pn11; P[5] = s12p;
      P[6] = s02p; P[7] = s12p; P[8] = pn22;

      if (uniform1h && k >= 12 && k + 1 < n) {
        let maxDiff = 0.0;
        for (let idx = 0; idx < 9; idx++) {
          const d = Math.abs(P[idx] - P_prev_post[idx]);
          if (d > maxDiff) maxDiff = d;
        }
        if (maxDiff < 1.0e-13) {
          // A_cl = I_KH * F_1h
          const c00 = a00 * fq1h.f0, c01 = a01 * fq1h.f1, c02 = a02 * fq1h.f2;
          const c10 = a10 * fq1h.f0, c11 = a11 * fq1h.f1, c12 = a12 * fq1h.f2;
          const c20 = a20 * fq1h.f0, c21 = a21 * fq1h.f1, c22 = a22 * fq1h.f2;
          for (let off = k + 1; off < n; off++) {
            const ry0 = y0Arr[off];
            const ry1 = y1Arr[off];
            const nx0 = c00 * x0 + c01 * x1 + c02 * x2 + (k00 * ry0 + k01 * ry1);
            const nx1 = c10 * x0 + c11 * x1 + c12 * x2 + (k10 * ry0 + k11 * ry1);
            const nx2 = c20 * x0 + c21 * x1 + c22 * x2 + (k20 * ry0 + k21 * ry1);
            x0 = nx0; x1 = nx1; x2 = nx2;
          }
          break;
        }
      }
    }

    return {
      x: [x0, x1, x2],
      P: [
        [P[0], P[1], P[2]],
        [P[3], P[4], P[5]],
        [P[6], P[7], P[8]],
      ],
    };
  }

  function fitStationOuParams(r, vJ, lamJEmp, phiSyn1, priorTauLoc, priorSigmaU, wOu) {
    const vLocEmp = Math.max(vJ - lamJEmp * lamJEmp, 0.04);
    const nm1 = r.length - 1;
    let sumProd = 0.0;
    for (let i = 0; i < nm1; i++) sumProd += r[i] * r[i + 1];
    const c1J = nm1 > 0 ? sumProd / nm1 : 0.0;
    const phiLocEmp = clamp((c1J - lamJEmp * lamJEmp * phiSyn1) / vLocEmp, 0.25, 0.92);
    const tauLocEmp = clamp(-1.0 / Math.log(phiLocEmp), 0.8, 12.0);
    const sigmaUEmp = Math.sqrt(Math.max(vLocEmp * (1.0 - phiLocEmp * phiLocEmp), 1.0e-4));
    const tauLoc = (1.0 - wOu) * priorTauLoc + wOu * tauLocEmp;
    const sigmaU = (1.0 - wOu) * priorSigmaU + wOu * sigmaUEmp;
    return [tauLoc, sigmaU];
  }

  // =========================================================================
  // Static Engine State & Initialization
  // =========================================================================
  const eng = {
    initialized: false,
    initPromise: null,
    preloadScheduled: false,
    initPayload: null,
    scalers: null,
    thermalCfg: null,
    numSteps: 0,
    numStations: 0,
    maxHorizonH: 168,
    lookbackKnots: 13,
    defaultModelId: 'pi_lstm',
    availableModels: [],
    modelMetaById: Object.create(null),
    modelPayloadById: Object.create(null),
    modelThetaById: Object.create(null),
    modelJsonPromises: Object.create(null),
    ortSessions: Object.create(null),
    ortSessionPromises: Object.create(null),
    operatingLimits: null,
    normParams: null,
    xFull: null,
    pEndsFull: null,
    mDotInHist: null,
    mDotOutHist: null,
    tInK: null,
    tOutK: null,
    tHoursF64: null,
    bvInterp: null,
    priorThermalCtx: null,
    onlineRefitCfg: null,
    X0Full: null,
    priorBetaIn: null,
    priorBetaOut: null,
    thermalRefitCache: new Map(),
  };

  function setupFromArtifacts(initPayload, scalers, thermalCfg) {
    const meta = initPayload.metadata;
    const data = initPayload.data;

    const numSteps = Number(meta.num_steps || (data.t_hours ? data.t_hours.length : 0));
    const numStations = Number((meta.stations && meta.stations.length) || (data.bv_x_km ? data.bv_x_km.length : 11));
    const maxHorizonH = Number(scalers.max_horizon_h || initPayload.max_horizon_h || 168);
    const lookbackKnots = Number(scalers.lookback_knots || 13);

    const tHoursF64 = new Float64Array(numSteps);
    const tInK = new Float64Array(numSteps);
    const tOutK = new Float64Array(numSteps);
    const mDotInHist = new Float64Array(numSteps);
    const mDotOutHist = new Float64Array(numSteps);
    for (let k = 0; k < numSteps; k++) {
      tHoursF64[k] = Number(data.t_hours[k]);
      tInK[k] = Number(data.T_in[k]) + CELSIUS_TO_KELVIN;
      tOutK[k] = Number(data.T_out[k]) + CELSIUS_TO_KELVIN;
      mDotInHist[k] = Number(data.m_dot_in[k]);
      mDotOutHist[k] = Number(data.m_dot_out[k]);
    }

    const qInQuad = causalTrapezoidalQuad(mDotInHist);
    const qOutQuad = causalTrapezoidalQuad(mDotOutHist);
    const tInKQuad = causalTrapezoidalQuad(tInK);
    const tOutKQuad = causalTrapezoidalQuad(tOutK);

    const lastBv = numStations - 1;
    const xFull = new Float32Array(numSteps * 6);
    const pEndsFull = new Float32Array(numSteps * 2);
    for (let k = 0; k < numSteps; k++) {
      const pRow = data.P_meas_bv[k];
      const pIn = Number(pRow[0]);
      const pOut = Number(pRow[lastBv]);
      const xOff = k * 6;
      xFull[xOff] = pIn;
      xFull[xOff + 1] = qInQuad[k];
      xFull[xOff + 2] = tInKQuad[k];
      xFull[xOff + 3] = pOut;
      xFull[xOff + 4] = qOutQuad[k];
      xFull[xOff + 5] = tOutKQuad[k];

      const pOff = k * 2;
      pEndsFull[pOff] = pIn;
      pEndsFull[pOff + 1] = pOut;
    }

    const piNorm = scalers.pi_gru_norm;
    const normParams = {
      x_hist_mean: Float32Array.from(piNorm.x_hist_mean),
      x_hist_std: Float32Array.from(piNorm.x_hist_std),
      u_fut_mean: Float32Array.from(piNorm.u_fut_mean),
      u_fut_std: Float32Array.from(piNorm.u_fut_std),
      theta_mean: Float32Array.from(piNorm.theta_mean),
      theta_std: Float32Array.from(piNorm.theta_std),
    };

    const bvInterp = precomputeBvInterpWeights(data.x_km, data.bv_x_km);

    const priorThermalCtx = buildKalmanContext(thermalCfg);
    const rawRefit = thermalCfg.online_refit || {};
    const onlineRefitCfg = {
      enabled: rawRefit.enabled !== undefined ? Boolean(rawRefit.enabled) : true,
      prior_ess_mean_h: Number(rawRefit.prior_ess_mean_h !== undefined ? rawRefit.prior_ess_mean_h : 24.0),
      prior_ess_harm_h: Number(rawRefit.prior_ess_harm_h !== undefined ? rawRefit.prior_ess_harm_h : 48.0),
      prior_ess_ou_h: Number(rawRefit.prior_ess_ou_h !== undefined ? rawRefit.prior_ess_ou_h : 120.0),
      min_ou_refit_h: Math.trunc(Number(rawRefit.min_ou_refit_h !== undefined ? rawRefit.min_ou_refit_h : 24)),
      prior_source: String(thermalCfg.prior_source || '371h_archive'),
    };

    const X0Full = new Float64Array(numSteps * 5);
    for (let k = 0; k < numSteps; k++) {
      const ch = priorThermalCtx.start_hour + tHoursF64[k];
      const off = k * 5;
      X0Full[off] = 1.0;
      X0Full[off + 1] = Math.cos(OMEGA_24H * ch);
      X0Full[off + 2] = Math.sin(OMEGA_24H * ch);
      X0Full[off + 3] = Math.cos(OMEGA_12H * ch);
      X0Full[off + 4] = Math.sin(OMEGA_12H * ch);
    }

    const priorBetaIn = Float64Array.from([
      priorThermalCtx.mu_in_K,
      priorThermalCtx.inlet_harm[0],
      priorThermalCtx.inlet_harm[1],
      priorThermalCtx.inlet_harm[2],
      priorThermalCtx.inlet_harm[3],
    ]);
    const priorBetaOut = Float64Array.from([
      priorThermalCtx.mu_out_K,
      priorThermalCtx.outlet_harm[0],
      priorThermalCtx.outlet_harm[1],
      priorThermalCtx.outlet_harm[2],
      priorThermalCtx.outlet_harm[3],
    ]);

    const defaultModelId = String(meta.default_model_id || 'pi_lstm');
    const availableModels = Array.isArray(meta.available_models) && meta.available_models.length > 0
      ? meta.available_models
      : [{
          id: defaultModelId,
          name: String((meta.model_info && meta.model_info.name) || 'PipeTwin-450'),
          short_name: String((meta.model_info && meta.model_info.short_name) || 'PI-LSTM'),
          overall_mae: meta.model_info && meta.model_info.overall_mae,
          overall_rmse: meta.model_info && meta.model_info.overall_rmse,
          r2_score: meta.model_info && meta.model_info.r2_score,
          onnx_file: `pipetwin_${defaultModelId}.onnx`,
          replay_file: `${defaultModelId}.npz`,
          is_default: true,
        }];

    const modelMetaById = Object.create(null);
    for (let i = 0; i < availableModels.length; i++) {
      const m = availableModels[i];
      modelMetaById[String(m.id)] = m;
    }

    eng.initPayload = initPayload;
    eng.scalers = scalers;
    eng.thermalCfg = thermalCfg;
    eng.numSteps = numSteps;
    eng.numStations = numStations;
    eng.maxHorizonH = maxHorizonH;
    eng.lookbackKnots = lookbackKnots;
    eng.defaultModelId = defaultModelId;
    eng.availableModels = availableModels;
    eng.modelMetaById = modelMetaById;
    eng.modelThetaById = Object.create(null);
    eng.modelThetaById[defaultModelId] = data.theta_hourly;
    eng.operatingLimits = Object.assign({}, meta.operating_limits);
    eng.normParams = normParams;
    eng.xFull = xFull;
    eng.pEndsFull = pEndsFull;
    eng.mDotInHist = mDotInHist;
    eng.mDotOutHist = mDotOutHist;
    eng.tInK = tInK;
    eng.tOutK = tOutK;
    eng.tHoursF64 = tHoursF64;
    eng.bvInterp = bvInterp;
    eng.priorThermalCtx = priorThermalCtx;
    eng.onlineRefitCfg = onlineRefitCfg;
    eng.X0Full = X0Full;
    eng.priorBetaIn = priorBetaIn;
    eng.priorBetaOut = priorBetaOut;
    eng.thermalRefitCache = new Map();
    eng.initialized = true;
  }

  async function fetchJsonStrict(url) {
    if (!nativeFetch) throw new Error('Native fetch is unavailable');
    const resp = await nativeFetch(url, { cache: 'no-cache' });
    if (!resp.ok) {
      throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
    }
    return resp.json();
  }

  async function ensureInitialized() {
    if (eng.initialized) return;
    if (!eng.initPromise) {
      eng.initPromise = (async () => {
        const [initPayload, scalers, thermalCfg] = await Promise.all([
          fetchJsonStrict('./data/init.json'),
          fetchJsonStrict('./data/scalers.json'),
          fetchJsonStrict('./data/thermal_model.json'),
        ]);
        setupFromArtifacts(initPayload, scalers, thermalCfg);
      })().catch((err) => {
        eng.initPromise = null;
        throw err;
      });
    }
    await eng.initPromise;
  }

  function scheduleDefaultOnnxPreload() {
    if (eng.preloadScheduled || !nativeFetch) return;
    eng.preloadScheduled = true;
    const trigger = () => {
      if (!eng.initialized || typeof root.ort === 'undefined') return;
      getOrLoadOrtSession(eng.defaultModelId).catch(() => {});
    };
    if (typeof root.setTimeout === 'function') {
      root.setTimeout(trigger, 1500);
    }
  }

  async function getOrLoadModelPayload(modelId) {
    await ensureInitialized();
    if (eng.modelPayloadById[modelId]) {
      return eng.modelPayloadById[modelId];
    }
    if (!eng.modelMetaById[modelId]) {
      return null;
    }
    if (!eng.modelJsonPromises[modelId]) {
      eng.modelJsonPromises[modelId] = fetchJsonStrict(`./data/model_${encodeURIComponent(modelId)}.json`)
        .then((payload) => {
          eng.modelPayloadById[modelId] = payload;
          if (payload && payload.data && payload.data.theta_hourly) {
            eng.modelThetaById[modelId] = payload.data.theta_hourly;
          }
          return payload;
        })
        .catch((err) => {
          delete eng.modelJsonPromises[modelId];
          throw err;
        });
    }
    return eng.modelJsonPromises[modelId];
  }

  async function getOrLoadOrtSession(modelId) {
    configureOrtEnv();
    if (eng.ortSessions[modelId]) {
      return eng.ortSessions[modelId];
    }
    if (!eng.ortSessionPromises[modelId]) {
      const ortLib = root.ort;
      if (!ortLib || !ortLib.InferenceSession) {
        throw new Error('onnxruntime-web (ort.InferenceSession) is not loaded');
      }
      const onnxUrl = `./model/pipetwin_${encodeURIComponent(modelId)}.onnx`;
      eng.ortSessionPromises[modelId] = ortLib.InferenceSession.create(onnxUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      })
        .then((session) => {
          eng.ortSessions[modelId] = session;
          return session;
        })
        .catch((err) => {
          delete eng.ortSessionPromises[modelId];
          throw err;
        });
    }
    return eng.ortSessionPromises[modelId];
  }

  // =========================================================================
  // Validation & Thermal Online Refit / Kalman Forecast
  // =========================================================================
  function HttpError(status, detail) {
    this.status = status;
    this.detail = detail;
  }

  function validateT0Horizon(t0Index, horizonH) {
    const t0 = Math.trunc(Number(t0Index));
    const h = Math.trunc(Number(horizonH));
    if (!Number.isFinite(Number(t0Index)) || t0 < 0 || t0 >= eng.numSteps) {
      throw new HttpError(422, `t0_index must be in [0, ${eng.numSteps - 1}], got ${t0}`);
    }
    if (!Number.isFinite(Number(horizonH)) || h < 1 || h > eng.maxHorizonH) {
      throw new HttpError(422, `horizon_h must be in [1, ${eng.maxHorizonH}], got ${h}`);
    }
    return [t0, h];
  }

  function resolveThermalRefitCfg(override) {
    const base = eng.onlineRefitCfg;
    if (!override) return base;

    let enabled = base.enabled;
    if (override.enabled !== undefined && override.enabled !== null) {
      if (typeof override.enabled !== 'boolean') {
        throw new HttpError(422, 'thermal_refit_override.enabled must be a boolean');
      }
      enabled = override.enabled;
    }

    const essKeys = ['prior_ess_mean_h', 'prior_ess_harm_h', 'prior_ess_ou_h'];
    const essVals = {
      prior_ess_mean_h: base.prior_ess_mean_h,
      prior_ess_harm_h: base.prior_ess_harm_h,
      prior_ess_ou_h: base.prior_ess_ou_h,
    };

    for (let i = 0; i < essKeys.length; i++) {
      const key = essKeys[i];
      if (override[key] !== undefined && override[key] !== null) {
        const rawVal = override[key];
        if (typeof rawVal === 'boolean') {
          throw new HttpError(422, `thermal_refit_override.${key} must be a positive number`);
        }
        const val = Number(rawVal);
        if (!Number.isFinite(val) || val <= 0.0 || val > 10000.0) {
          throw new HttpError(422, `thermal_refit_override.${key} must be in (0, 10000], got ${val}`);
        }
        essVals[key] = val;
      }
    }

    return {
      enabled,
      prior_ess_mean_h: essVals.prior_ess_mean_h,
      prior_ess_harm_h: essVals.prior_ess_harm_h,
      prior_ess_ou_h: essVals.prior_ess_ou_h,
      min_ou_refit_h: base.min_ou_refit_h,
      prior_source: base.prior_source,
    };
  }

  function onlineRefitAndFilterCausal(t0Index, refitCfg) {
    const cfg = refitCfg || eng.onlineRefitCfg;
    const cacheKey = `${t0Index}|${cfg.enabled ? 1 : 0}|${cfg.prior_ess_mean_h}|${cfg.prior_ess_harm_h}|${cfg.prior_ess_ou_h}`;
    if (eng.thermalRefitCache.has(cacheKey)) {
      return eng.thermalRefitCache.get(cacheKey);
    }

    const tRefitStart = performance.now();
    const priorCtx = eng.priorThermalCtx;
    const nObs = t0Index + 1;
    const priorEssMeanH = Number(cfg.prior_ess_mean_h);
    const priorEssHarmH = Number(cfg.prior_ess_harm_h);

    const tHist = eng.tHoursF64.subarray(0, nObs);
    const tInHist = eng.tInK.subarray(0, nObs);
    const tOutHist = eng.tOutK.subarray(0, nObs);

    if (!cfg.enabled) {
      const kf = runKalmanFilterLastOnly(priorCtx, tHist, tInHist, tOutHist, null, null);
      const refitMs = performance.now() - tRefitStart;
      const refitInfo = {
        prior_source: cfg.prior_source,
        refit_mode: 'static_prior',
        n_obs_used: nObs,
        prior_weight_pct: 100.0,
        mu_in_C: round2(priorCtx.mu_in_K - CELSIUS_TO_KELVIN),
        mu_out_C: round2(priorCtx.mu_out_K - CELSIUS_TO_KELVIN),
        tau_syn_hr: roundN(priorCtx.tau_syn_hr, 1),
        tau_loc_in_hr: round2(priorCtx.tau_loc_in_hr),
        tau_loc_out_hr: round2(priorCtx.tau_loc_out_hr),
        refit_ms: round2(refitMs),
      };
      if (eng.thermalRefitCache.size >= MAX_REFIT_CACHE) {
        const oldest = eng.thermalRefitCache.keys().next().value;
        eng.thermalRefitCache.delete(oldest);
      }
      const entry = { ctx: priorCtx, x0: kf.x, P0: kf.P, refitInfo };
      eng.thermalRefitCache.set(cacheKey, entry);
      return entry;
    }

    // A. Closed-form Bayesian MAP / Ridge refit of [mu, c1, s1, c2, s2]
    const X0 = eng.X0Full;
    const lambdaDiag = [priorEssMeanH, priorEssHarmH, priorEssHarmH, priorEssHarmH, priorEssHarmH];
    const A = new Float64Array(25);
    const rhsIn = new Float64Array(5);
    const rhsOut = new Float64Array(5);

    for (let k = 0; k < nObs; k++) {
      const off = k * 5;
      const x0 = X0[off], x1 = X0[off + 1], x2 = X0[off + 2], x3 = X0[off + 3], x4 = X0[off + 4];
      const tin = tInHist[k];
      const tout = tOutHist[k];

      rhsIn[0] += x0 * tin; rhsIn[1] += x1 * tin; rhsIn[2] += x2 * tin; rhsIn[3] += x3 * tin; rhsIn[4] += x4 * tin;
      rhsOut[0] += x0 * tout; rhsOut[1] += x1 * tout; rhsOut[2] += x2 * tout; rhsOut[3] += x3 * tout; rhsOut[4] += x4 * tout;

      A[0] += x0 * x0; A[1] += x0 * x1; A[2] += x0 * x2; A[3] += x0 * x3; A[4] += x0 * x4;
      A[6] += x1 * x1; A[7] += x1 * x2; A[8] += x1 * x3; A[9] += x1 * x4;
      A[12] += x2 * x2; A[13] += x2 * x3; A[14] += x2 * x4;
      A[18] += x3 * x3; A[19] += x3 * x4;
      A[24] += x4 * x4;
    }
    // Mirror upper triangle to lower triangle and add Lambda
    for (let r = 0; r < 5; r++) {
      for (let c = 0; c < r; c++) {
        A[r * 5 + c] = A[c * 5 + r];
      }
      A[r * 5 + r] += lambdaDiag[r];
      rhsIn[r] += lambdaDiag[r] * eng.priorBetaIn[r];
      rhsOut[r] += lambdaDiag[r] * eng.priorBetaOut[r];
    }

    const betaIn = solveLinear5x5(A, rhsIn);
    const betaOut = solveLinear5x5(A, rhsOut);

    const muInK = betaIn[0];
    const muOutK = betaOut[0];
    const inletHarm = [betaIn[1], betaIn[2], betaIn[3], betaIn[4]];
    const outletHarm = [betaOut[1], betaOut[2], betaOut[3], betaOut[4]];

    // B. Causal Empirical-Bayes Shrinkage Refit of OU Parameters
    const rIn = new Float64Array(nObs);
    const rOut = new Float64Array(nObs);
    for (let k = 0; k < nObs; k++) {
      const off = k * 5;
      const x0 = X0[off], x1 = X0[off + 1], x2 = X0[off + 2], x3 = X0[off + 3], x4 = X0[off + 4];
      rIn[k] = tInHist[k] - (betaIn[0] * x0 + betaIn[1] * x1 + betaIn[2] * x2 + betaIn[3] * x3 + betaIn[4] * x4);
      rOut[k] = tOutHist[k] - (betaOut[0] * x0 + betaOut[1] * x1 + betaOut[2] * x2 + betaOut[3] * x3 + betaOut[4] * x4);
    }

    const priorTauSyn = priorCtx.tau_syn_hr;
    const priorLamIn = priorCtx.lambda_in_K;
    const priorLamOut = priorCtx.lambda_out_K;
    const priorTauLocIn = priorCtx.tau_loc_in_hr;
    const priorTauLocOut = priorCtx.tau_loc_out_hr;
    const priorSigmaUIn = priorCtx.sigma_u_in_K;
    const priorSigmaUOut = priorCtx.sigma_u_out_K;

    let tauSyn = priorTauSyn;
    let lamIn = priorLamIn;
    let lamOut = priorLamOut;
    let tauLocIn = priorTauLocIn;
    let tauLocOut = priorTauLocOut;
    let sigmaUIn = priorSigmaUIn;
    let sigmaUOut = priorSigmaUOut;

    const minOuH = cfg.min_ou_refit_h;
    const priorEssOuH = Number(cfg.prior_ess_ou_h);
    const excess = Math.max(0, nObs - minOuH);
    const wOu = excess / (excess + priorEssOuH);

    if (wOu > 0.0) {
      const vIn = Math.max(popVariance(rIn), 0.04);
      const vOut = Math.max(popVariance(rOut), 0.04);
      let c0Sum = 0.0;
      for (let k = 0; k < nObs; k++) c0Sum += rIn[k] * rOut[k];
      const c0 = c0Sum / nObs;

      let tauSynEmp = priorTauSyn;
      if (nObs > 8) {
        const nm6 = nObs - 6;
        let s1 = 0.0;
        let s2 = 0.0;
        for (let k = 0; k < nm6; k++) {
          s1 += rIn[k] * rOut[k + 6];
          s2 += rOut[k] * rIn[k + 6];
        }
        const c6 = 0.5 * ((s1 / nm6) + (s2 / nm6));
        if (c0 > 1.0e-4 && c6 / c0 > 0.0 && c6 / c0 < 1.0) {
          tauSynEmp = clamp(-6.0 / Math.log(c6 / c0), 12.0, 120.0);
        }
      }
      tauSyn = (1.0 - wOu) * priorTauSyn + wOu * tauSynEmp;

      const ratio = priorLamIn / Math.max(priorLamOut, 1.0e-6);
      let lamInEmp = priorLamIn;
      let lamOutEmp = priorLamOut;
      if (c0 > 1.0e-4) {
        lamOutEmp = Math.sqrt(c0 / ratio);
        lamInEmp = lamOutEmp * ratio;
        lamInEmp = Math.min(lamInEmp, Math.sqrt(0.85 * vIn));
        lamOutEmp = Math.min(lamOutEmp, Math.sqrt(0.85 * vOut));
        lamIn = (1.0 - wOu) * priorLamIn + wOu * lamInEmp;
        lamOut = (1.0 - wOu) * priorLamOut + wOu * lamOutEmp;
      }

      const phiSyn1 = Math.exp(-1.0 / tauSyn);
      [tauLocIn, sigmaUIn] = fitStationOuParams(
        rIn, vIn, lamInEmp, phiSyn1, priorTauLocIn, priorSigmaUIn, wOu
      );
      [tauLocOut, sigmaUOut] = fitStationOuParams(
        rOut, vOut, lamOutEmp, phiSyn1, priorTauLocOut, priorSigmaUOut, wOu
      );
    }

    // C. Strictly Causal Kalman Filter on [0..t0Index]
    const ctxT0 = makeKalmanCtxFromScalars({
      model_name: priorCtx.model_name,
      start_hour: priorCtx.start_hour,
      z_crit_90: priorCtx.z_crit_90,
      mu_in_K: muInK,
      mu_out_K: muOutK,
      inlet_harm: inletHarm,
      outlet_harm: outletHarm,
      tau_syn_hr: tauSyn,
      lambda_in_K: lamIn,
      lambda_out_K: lamOut,
      tau_loc_in_hr: tauLocIn,
      tau_loc_out_hr: tauLocOut,
      sigma_u_in_K: sigmaUIn,
      sigma_u_out_K: sigmaUOut,
      obs_noise_in_K: priorCtx.obs_noise_in_K,
      obs_noise_out_K: priorCtx.obs_noise_out_K,
      kalman_q_scale: priorCtx.kalman_q_scale,
    });

    const kf = runKalmanFilterLastOnly(ctxT0, tHist, tInHist, tOutHist, rIn, rOut);
    const refitMs = performance.now() - tRefitStart;
    const refitInfo = {
      prior_source: cfg.prior_source,
      refit_mode: 'online_bayesian_map',
      n_obs_used: nObs,
      prior_weight_pct: roundN((100.0 * priorEssHarmH) / (nObs + priorEssHarmH), 1),
      mu_in_C: round2(muInK - CELSIUS_TO_KELVIN),
      mu_out_C: round2(muOutK - CELSIUS_TO_KELVIN),
      tau_syn_hr: roundN(tauSyn, 1),
      tau_loc_in_hr: round2(tauLocIn),
      tau_loc_out_hr: round2(tauLocOut),
      refit_ms: round2(refitMs),
    };

    if (eng.thermalRefitCache.size >= MAX_REFIT_CACHE) {
      const oldest = eng.thermalRefitCache.keys().next().value;
      eng.thermalRefitCache.delete(oldest);
    }
    const entry = { ctx: ctxT0, x0: kf.x, P0: kf.P, refitInfo };
    eng.thermalRefitCache.set(cacheKey, entry);
    return entry;
  }

  function predictKalmanThermal(t0Index, horizonH, refitCfg) {
    const { ctx, x0, P0, refitInfo } = onlineRefitAndFilterCausal(t0Index, refitCfg);
    const t0Hr = eng.tHoursF64[t0Index];
    const zCrit = ctx.z_crit_90;
    const startHour = ctx.start_hour;
    const lamIn = ctx.lambda_in_K;
    const lamOut = ctx.lambda_out_K;
    const qScale = ctx.kalman_q_scale;
    const uInVar = ctx.u_in_stat_var;
    const uOutVar = ctx.u_out_stat_var;

    const T_in_mean_K = new Float64Array(horizonH);
    const T_out_mean_K = new Float64Array(horizonH);
    const T_in_lo90_K = new Float64Array(horizonH);
    const T_in_hi90_K = new Float64Array(horizonH);
    const T_out_lo90_K = new Float64Array(horizonH);
    const T_out_hi90_K = new Float64Array(horizonH);

    for (let idx = 0; idx < horizonH; idx++) {
      const tau = idx + 1;
      const phi0 = Math.exp(-tau / ctx.tau_syn_hr);
      const phi1 = Math.exp(-tau / ctx.tau_loc_in_hr);
      const phi2 = Math.exp(-tau / ctx.tau_loc_out_hr);

      const xh0 = phi0 * x0[0];
      const xh1 = phi1 * x0[1];
      const xh2 = phi2 * x0[2];

      const yhIn = lamIn * xh0 + xh1;
      const yhOut = lamOut * xh0 + xh2;

      const ch = startHour + t0Hr + tau;
      const tInMean = ctx.mu_in_K + evalDiurnalHarmonics(ch, ctx.inlet_harm) + yhIn;
      const tOutMean = ctx.mu_out_K + evalDiurnalHarmonics(ch, ctx.outlet_harm) + yhOut;

      const qd0 = qScale * Math.max(1.0 - phi0 * phi0, 0.0) * 1.0;
      const qd1 = qScale * Math.max(1.0 - phi1 * phi1, 0.0) * uInVar;
      const qd2 = qScale * Math.max(1.0 - phi2 * phi2, 0.0) * uOutVar;

      // h0_phi = [lamIn * phi0, phi1, 0], h1_phi = [lamOut * phi0, 0, phi2]
      const hpIn0 = lamIn * phi0;
      const hpIn1 = phi1;
      const p0In = hpIn0 * (P0[0][0] * hpIn0 + P0[0][1] * hpIn1) +
                   hpIn1 * (P0[1][0] * hpIn0 + P0[1][1] * hpIn1);
      const varIn = p0In + qd0 * (lamIn * lamIn) + qd1 + ctx.R00;

      const hpOut0 = lamOut * phi0;
      const hpOut2 = phi2;
      const p0Out = hpOut0 * (P0[0][0] * hpOut0 + P0[0][2] * hpOut2) +
                    hpOut2 * (P0[2][0] * hpOut0 + P0[2][2] * hpOut2);
      const varOut = p0Out + qd0 * (lamOut * lamOut) + qd2 + ctx.R11;

      const stdIn = Math.sqrt(Math.max(varIn, 0.0));
      const stdOut = Math.sqrt(Math.max(varOut, 0.0));

      T_in_mean_K[idx] = tInMean;
      T_out_mean_K[idx] = tOutMean;
      T_in_lo90_K[idx] = tInMean - zCrit * stdIn;
      T_in_hi90_K[idx] = tInMean + zCrit * stdIn;
      T_out_lo90_K[idx] = tOutMean - zCrit * stdOut;
      T_out_hi90_K[idx] = tOutMean + zCrit * stdOut;
    }

    return {
      T_in_mean_K,
      T_out_mean_K,
      T_in_lo90_K,
      T_in_hi90_K,
      T_out_lo90_K,
      T_out_hi90_K,
      refitInfo,
    };
  }

  function formatThermalCelsius(therm) {
    const n = therm.T_in_mean_K.length;
    const T_in_future = new Array(n);
    const T_out_future = new Array(n);
    const T_in_lo90_future = new Array(n);
    const T_in_hi90_future = new Array(n);
    const T_out_lo90_future = new Array(n);
    const T_out_hi90_future = new Array(n);
    for (let i = 0; i < n; i++) {
      T_in_future[i] = round2(therm.T_in_mean_K[i] - CELSIUS_TO_KELVIN);
      T_out_future[i] = round2(therm.T_out_mean_K[i] - CELSIUS_TO_KELVIN);
      T_in_lo90_future[i] = round2(therm.T_in_lo90_K[i] - CELSIUS_TO_KELVIN);
      T_in_hi90_future[i] = round2(therm.T_in_hi90_K[i] - CELSIUS_TO_KELVIN);
      T_out_lo90_future[i] = round2(therm.T_out_lo90_K[i] - CELSIUS_TO_KELVIN);
      T_out_hi90_future[i] = round2(therm.T_out_hi90_K[i] - CELSIUS_TO_KELVIN);
    }
    return {
      T_in_future,
      T_out_future,
      T_in_lo90_future,
      T_in_hi90_future,
      T_out_lo90_future,
      T_out_hi90_future,
    };
  }

  // =========================================================================
  // Endpoint Handlers
  // =========================================================================
  async function handleGetInit() {
    await ensureInitialized();
    scheduleDefaultOnnxPreload();
    return { status: 200, body: eng.initPayload };
  }

  async function handleGetHealth() {
    await ensureInitialized();
    return {
      status: 200,
      body: {
        status: 'ok',
        mode: 'static_wasm',
        num_steps: eng.numSteps,
        num_stations: eng.numStations,
        model: String((eng.initPayload.metadata.model_info && eng.initPayload.metadata.model_info.name) || 'PipeTwin-450'),
        default_model_id: eng.defaultModelId,
        available_models: eng.availableModels.map((m) => String(m.id)),
        forecast_ready: true,
        thermal_model_ready: true,
        thermal_model_mode: '371h_prior_online_refit',
        max_horizon_h: eng.maxHorizonH,
      },
    };
  }

  async function handleGetModels() {
    await ensureInitialized();
    return {
      status: 200,
      body: {
        default_model_id: eng.defaultModelId,
        models: eng.availableModels,
      },
    };
  }

  async function handleGetModelReplay(modelId) {
    await ensureInitialized();
    const payload = await getOrLoadModelPayload(modelId);
    if (!payload) {
      return { status: 404, body: { detail: `Unknown model_id: ${modelId}` } };
    }
    return { status: 200, body: payload };
  }

  function parseOptionalBool(raw, name) {
    if (raw === null || raw === undefined || raw === '') return null;
    const s = String(raw).trim().toLowerCase();
    if (s === 'true' || s === '1') return true;
    if (s === 'false' || s === '0') return false;
    throw new HttpError(422, `${name} must be a boolean`);
  }

  function parseOptionalFloat(raw, name) {
    if (raw === null || raw === undefined || raw === '') return null;
    const v = Number(raw);
    if (!Number.isFinite(v)) {
      throw new HttpError(422, `${name} must be a finite number`);
    }
    return v;
  }

  async function handleGetThermalPreview(searchParams) {
    await ensureInitialized();
    const rawT0 = searchParams.get('t0_index');
    const rawH = searchParams.get('horizon_h');
    const t0Arg = rawT0 === null ? 0 : Number(rawT0);
    const hArg = rawH === null ? 48 : Number(rawH);
    const [t0, h] = validateT0Horizon(t0Arg, hArg);

    const override = {};
    let hasOverride = false;
    const onlineRefit = parseOptionalBool(searchParams.get('online_refit'), 'online_refit');
    if (onlineRefit !== null) {
      override.enabled = onlineRefit;
      hasOverride = true;
    }
    const essMean = parseOptionalFloat(searchParams.get('prior_ess_mean_h'), 'prior_ess_mean_h');
    if (essMean !== null) {
      override.prior_ess_mean_h = essMean;
      hasOverride = true;
    }
    const essHarm = parseOptionalFloat(searchParams.get('prior_ess_harm_h'), 'prior_ess_harm_h');
    if (essHarm !== null) {
      override.prior_ess_harm_h = essHarm;
      hasOverride = true;
    }
    const essOu = parseOptionalFloat(searchParams.get('prior_ess_ou_h'), 'prior_ess_ou_h');
    if (essOu !== null) {
      override.prior_ess_ou_h = essOu;
      hasOverride = true;
    }

    const refitCfg = resolveThermalRefitCfg(hasOverride ? override : null);
    const therm = predictKalmanThermal(t0, h, refitCfg);
    return {
      status: 200,
      body: Object.assign(
        {
          t0_index: t0,
          horizon_h: h,
          thermal_model_name: eng.priorThermalCtx.model_name,
        },
        formatThermalCelsius(therm),
        { thermal_refit_info: therm.refitInfo }
      ),
    };
  }

  async function handlePostForecast(req) {
    await ensureInitialized();
    if (!req || typeof req !== 'object') {
      throw new HttpError(422, 'Request body must be a JSON object');
    }

    const limits = eng.operatingLimits;
    const minFlow = Number(limits.min_mass_flow);
    const maxFlow = Number(limits.max_mass_flow);
    const maopBar = req.maop_bar_override === undefined || req.maop_bar_override === null
      ? Number(limits.maop_bar)
      : Number(req.maop_bar_override);
    const minDeliveryBar = req.min_delivery_bar_override === undefined || req.min_delivery_bar_override === null
      ? Number(limits.min_delivery_bar)
      : Number(req.min_delivery_bar_override);

    if (!(Number.isFinite(maopBar) && Number.isFinite(minDeliveryBar))) {
      throw new HttpError(422, 'maop_bar_override and min_delivery_bar_override must be finite');
    }
    if (minDeliveryBar >= maopBar) {
      throw new HttpError(
        422,
        `min_delivery_bar (${minDeliveryBar}) must be strictly less than maop_bar (${maopBar})`
      );
    }

    const [t0, horizonH] = validateT0Horizon(req.t0_index, req.horizon_h);
    if (!Array.isArray(req.m_dot_in) || !Array.isArray(req.m_dot_out) ||
        req.m_dot_in.length !== horizonH || req.m_dot_out.length !== horizonH) {
      const lenIn = Array.isArray(req.m_dot_in) ? req.m_dot_in.length : 'invalid';
      const lenOut = Array.isArray(req.m_dot_out) ? req.m_dot_out.length : 'invalid';
      throw new HttpError(422, `m_dot_in (len=${lenIn}) and m_dot_out (len=${lenOut}) must both match horizon_h=${horizonH}`);
    }

    const mIn = new Float64Array(horizonH);
    const mOut = new Float64Array(horizonH);
    for (let i = 0; i < horizonH; i++) {
      const vi = Number(req.m_dot_in[i]);
      const vo = Number(req.m_dot_out[i]);
      if (!Number.isFinite(vi) || !Number.isFinite(vo)) {
        throw new HttpError(422, 'm_dot_in and m_dot_out must contain finite values');
      }
      if (vi < minFlow || vi > maxFlow) {
        throw new HttpError(422, `m_dot_in values must lie within [${minFlow}, ${maxFlow}] kg/s`);
      }
      if (vo < minFlow || vo > maxFlow) {
        throw new HttpError(422, `m_dot_out values must lie within [${minFlow}, ${maxFlow}] kg/s`);
      }
      mIn[i] = vi;
      mOut[i] = vo;
    }

    const effModelId = req.model_id === undefined || req.model_id === null
      ? eng.defaultModelId
      : String(req.model_id);
    const modelMeta = eng.modelMetaById[effModelId];
    if (!modelMeta) {
      throw new HttpError(422, `Unknown model_id: '${effModelId}'`);
    }

    const thetaVec = new Float32Array(3);
    if (req.theta_override !== undefined && req.theta_override !== null) {
      if (!Array.isArray(req.theta_override) || req.theta_override.length !== 3) {
        const lenTh = Array.isArray(req.theta_override) ? req.theta_override.length : 'invalid';
        throw new HttpError(422, `theta_override must have 3 elements [alpha_eps, k_c, eps_drift], got ${lenTh}`);
      }
      const alphaEps = Number(req.theta_override[0]);
      const kc = Number(req.theta_override[1]);
      const epsDrift = Number(req.theta_override[2]);
      if (!(Number.isFinite(alphaEps) && Number.isFinite(kc) && Number.isFinite(epsDrift))) {
        throw new HttpError(422, 'theta_override must contain finite values');
      }
      if (alphaEps < 0.5 || alphaEps > 2.0) {
        throw new HttpError(422, `theta_override[0] (alpha_eps) must be in [0.5, 2.0], got ${alphaEps}`);
      }
      if (kc < 0.7 || kc > 1.3) {
        throw new HttpError(422, `theta_override[1] (k_c) must be in [0.7, 1.3], got ${kc}`);
      }
      if (epsDrift < -10.0 || epsDrift > 10.0) {
        throw new HttpError(422, `theta_override[2] (eps_drift) must be in [-10.0, 10.0], got ${epsDrift}`);
      }
      thetaVec[0] = alphaEps;
      thetaVec[1] = kc;
      thetaVec[2] = epsDrift;
    } else {
      if (!eng.modelThetaById[effModelId]) {
        await getOrLoadModelPayload(effModelId);
      }
      const thHourly = eng.modelThetaById[effModelId] || eng.initPayload.data.theta_hourly;
      const row = thHourly[t0] || [1.0, 1.0, 0.0];
      thetaVec[0] = Number(row[0]);
      thetaVec[1] = Number(row[1]);
      thetaVec[2] = Number(row[2]);
    }

    const refitCfg = resolveThermalRefitCfg(req.thermal_refit_override || null);
    const ortSession = await getOrLoadOrtSession(effModelId);

    // Strictly causal 13-knot lookback window [t0 - 12 .. t0] with cold-padding at idx 0
    const L = eng.lookbackKnots;
    const norm = eng.normParams;
    const xHistNormData = new Float32Array(L * 6);
    for (let k = 0; k < L; k++) {
      const srcIdx = Math.max(0, t0 - (L - 1) + k);
      const srcOff = srcIdx * 6;
      const dstOff = k * 6;
      for (let c = 0; c < 6; c++) {
        xHistNormData[dstOff + c] = (eng.xFull[srcOff + c] - norm.x_hist_mean[c]) / norm.x_hist_std[c];
      }
    }

    const p0EndsData = new Float32Array([
      eng.pEndsFull[t0 * 2],
      eng.pEndsFull[t0 * 2 + 1],
    ]);

    const thetaNormData = new Float32Array(3);
    for (let c = 0; c < 3; c++) {
      thetaNormData[c] = (thetaVec[c] - norm.theta_mean[c]) / norm.theta_std[c];
    }

    const tStart = performance.now();

    // Causal 3-state Kalman boundary temperature forecast + trapezoidal quadrature
    const therm = predictKalmanThermal(t0, horizonH, refitCfg);
    const uFutNormData = new Float32Array(horizonH * 4);
    let prevIn = eng.mDotInHist[t0];
    let prevOut = eng.mDotOutHist[t0];
    let prevTin = eng.tInK[t0];
    let prevTout = eng.tOutK[t0];

    for (let h = 0; h < horizonH; h++) {
      const curIn = mIn[h];
      const curOut = mOut[h];
      const curTin = therm.T_in_mean_K[h];
      const curTout = therm.T_out_mean_K[h];

      const qIn = Math.fround(0.5 * (prevIn + curIn));
      const tIn = Math.fround(0.5 * (prevTin + curTin));
      const qOut = Math.fround(0.5 * (prevOut + curOut));
      const tOut = Math.fround(0.5 * (prevTout + curTout));

      const off = h * 4;
      uFutNormData[off] = (qIn - norm.u_fut_mean[0]) / norm.u_fut_std[0];
      uFutNormData[off + 1] = (tIn - norm.u_fut_mean[1]) / norm.u_fut_std[1];
      uFutNormData[off + 2] = (qOut - norm.u_fut_mean[2]) / norm.u_fut_std[2];
      uFutNormData[off + 3] = (tOut - norm.u_fut_mean[3]) / norm.u_fut_std[3];

      prevIn = curIn;
      prevOut = curOut;
      prevTin = curTin;
      prevTout = curTout;
    }

    const ortLib = root.ort;
    const feeds = {
      X_hist_norm: new ortLib.Tensor('float32', xHistNormData, [1, L, 6]),
      P_0_ends: new ortLib.Tensor('float32', p0EndsData, [1, 2]),
      U_fut_norm: new ortLib.Tensor('float32', uFutNormData, [1, horizonH, 4]),
      theta_norm: new ortLib.Tensor('float32', thetaNormData, [1, 3]),
    };

    const ortResults = await ortSession.run(feeds, ['P_nodes_fut', 'linepack_t_fut']);
    const pNodesFlat = ortResults.P_nodes_fut.data;
    const lpFutFlat = ortResults.linepack_t_fut.data;
    const numNodes = Math.trunc(pNodesFlat.length / horizonH);
    const { idxLo, idxHi, alpha } = eng.bvInterp;
    const numBv = idxLo.length;

    const pPredFuture = new Array(horizonH);
    const pPredBvFuture = new Array(horizonH);
    const linepackFuture = new Array(horizonH);

    let maxPressureBar = -Infinity;
    let minPressureBar = Infinity;
    const maopBreachSteps = [];
    const minDeliveryBreachSteps = [];

    for (let h = 0; h < horizonH; h++) {
      const base = h * numNodes;
      const nodeRow = new Array(numNodes);
      let rowMax = -Infinity;
      let rowMin = Infinity;
      for (let j = 0; j < numNodes; j++) {
        const pv = Number(pNodesFlat[base + j]);
        if (pv > rowMax) rowMax = pv;
        if (pv < rowMin) rowMin = pv;
        nodeRow[j] = round4(pv);
      }
      if (rowMax > maxPressureBar) maxPressureBar = rowMax;
      if (rowMin < minPressureBar) minPressureBar = rowMin;
      if (rowMax > maopBar) maopBreachSteps.push(h);
      if (rowMin < minDeliveryBar) minDeliveryBreachSteps.push(h);

      const bvRow = new Array(numBv);
      for (let b = 0; b < numBv; b++) {
        const pLo = Number(pNodesFlat[base + idxLo[b]]);
        const pHi = Number(pNodesFlat[base + idxHi[b]]);
        const a = alpha[b];
        bvRow[b] = round4((1.0 - a) * pLo + a * pHi);
      }

      pPredFuture[h] = nodeRow;
      pPredBvFuture[h] = bvRow;
      linepackFuture[h] = round2(lpFutFlat[h]);
    }

    const inferenceMs = performance.now() - tStart;

    return {
      status: 200,
      body: Object.assign(
        {
          t0_index: t0,
          horizon_h: horizonH,
          model_id: effModelId,
          model_name: String(modelMeta.name),
          inference_ms: round2(inferenceMs),
          P_pred_future: pPredFuture,
          P_pred_bv_future: pPredBvFuture,
          linepack_t_future: linepackFuture,
        },
        formatThermalCelsius(therm),
        {
          thermal_model_used: true,
          thermal_refit_info: therm.refitInfo,
          theta_used: [
            round5(thetaVec[0]),
            round5(thetaVec[1]),
            round5(thetaVec[2]),
          ],
          violations: {
            max_pressure_bar: round4(maxPressureBar),
            min_pressure_bar: round4(minPressureBar),
            maop_breach: maxPressureBar > maopBar,
            min_delivery_breach: minPressureBar < minDeliveryBar,
            maop_breach_steps: maopBreachSteps,
            min_delivery_breach_steps: minDeliveryBreachSteps,
          },
        }
      ),
    };
  }

  // =========================================================================
  // Fetch Interceptor
  // =========================================================================
  function makeJsonResponse(status, body) {
    return new Response(JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    });
  }

  function extractApiPath(input) {
    const rawUrl = typeof input === 'string'
      ? input
      : (input && typeof input.url === 'string' ? input.url : String(input));
    const baseHref = root.location && root.location.href ? root.location.href : 'http://localhost/';
    const parsed = new URL(rawUrl, baseHref);
    const pathname = parsed.pathname;
    const apiIdx = pathname.indexOf('/api/');
    if (apiIdx === -1) return null;
    return {
      apiPath: pathname.slice(apiIdx),
      searchParams: parsed.searchParams,
    };
  }

  async function dispatchApiRequest(apiPath, searchParams, init) {
    const method = ((init && init.method) || 'GET').toUpperCase();
    try {
      if (method === 'GET' && apiPath === '/api/init') {
        const res = await handleGetInit();
        return makeJsonResponse(res.status, res.body);
      }
      if (method === 'GET' && apiPath === '/api/health') {
        const res = await handleGetHealth();
        return makeJsonResponse(res.status, res.body);
      }
      if (method === 'GET' && apiPath === '/api/models') {
        const res = await handleGetModels();
        return makeJsonResponse(res.status, res.body);
      }
      if (method === 'GET' && apiPath.startsWith('/api/model/')) {
        const modelId = decodeURIComponent(apiPath.slice('/api/model/'.length));
        const res = await handleGetModelReplay(modelId);
        return makeJsonResponse(res.status, res.body);
      }
      if (method === 'GET' && apiPath === '/api/thermal_preview') {
        const res = await handleGetThermalPreview(searchParams);
        return makeJsonResponse(res.status, res.body);
      }
      if (method === 'POST' && apiPath === '/api/forecast') {
        let reqBody = null;
        if (init && typeof init.body === 'string') {
          reqBody = JSON.parse(init.body);
        } else if (init && init.body && typeof init.body === 'object') {
          reqBody = init.body;
        }
        const res = await handlePostForecast(reqBody);
        return makeJsonResponse(res.status, res.body);
      }
      return makeJsonResponse(404, { detail: `Not Found: ${method} ${apiPath}` });
    } catch (err) {
      if (err instanceof HttpError) {
        return makeJsonResponse(err.status, { detail: err.detail });
      }
      if (err instanceof SyntaxError) {
        return makeJsonResponse(422, { detail: `Invalid JSON request body: ${err.message}` });
      }
      return makeJsonResponse(500, { detail: err && err.message ? err.message : String(err) });
    }
  }

  if (nativeFetch) {
    root.fetch = function staticEngineFetch(input, init) {
      const matched = extractApiPath(input);
      if (!matched) {
        return nativeFetch(input, init);
      }
      return dispatchApiRequest(matched.apiPath, matched.searchParams, init);
    };
  }

  const exportedApi = {
    CELSIUS_TO_KELVIN,
    OMEGA_24H,
    OMEGA_12H,
    DEFAULT_Z_CRIT_90,
    configureOrtEnv,
    initFromObjects: setupFromArtifacts,
    ensureInitialized,
    causalTrapezoidalQuad,
    precomputeBvInterpWeights,
    evalDiurnalHarmonics,
    solveLinear5x5,
    makeKalmanCtxFromScalars,
    buildKalmanContext,
    onlineRefitAndFilterCausal,
    predictKalmanThermal,
    formatThermalCelsius,
    resolveThermalRefitCfg,
    handleGetInit,
    handleGetHealth,
    handleGetModels,
    handleGetModelReplay,
    handleGetThermalPreview,
    handlePostForecast,
    dispatchApiRequest,
    _state: eng,
  };

  root.__PIPETWIN_STATIC_ENGINE__ = exportedApi;

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportedApi;
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
