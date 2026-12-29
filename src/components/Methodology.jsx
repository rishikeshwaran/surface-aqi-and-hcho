import { useState, useRef, useEffect } from 'react';
import { formatDateTimeIST } from '../utils';

const PLOT_CARDS = [
  { file: 'actual_vs_predicted_pm25.png', title: 'Actual vs. Predicted PM₂.₅' },
  { file: 'model_rmse_mae_comparison.png', title: 'Ridge vs. RF vs. XGBoost RMSE & MAE' },
  { file: 'feature_importance.png', title: 'Feature Importance' },
  { file: 'timeseries_validation.png', title: 'Time-Series Validation Holdout' },
  { file: 'spatial_prediction_error.png', title: 'Spatial Prediction Error Map' },
  { file: 'hcho_fire_correlation.png', title: 'HCHO & NASA FIRMS Correlation' },
  { file: 'aod_vs_predicted_pm25_maps.png', title: 'Satellite AOD vs. Predicted PM₂.₅' },
];

const SAMPLE_CPCB_CSV = `station,lat,lon,date,pm25,pm10,no2,so2,co,o3,nh3,pb
Chennai_Velachery,12.98,80.22,2026-12-21,62,79,18,12,0.5,118,22,0.08
Delhi_AnandVihar,28.65,77.31,2026-12-21,115,178,44,24,1.4,142,35,0.14
Amritsar_GoldenTemple,31.62,74.88,2026-12-21,74,102,21,15,0.9,110,28,0.09
Ludhiana_PAU,30.90,75.81,2026-12-21,68,94,19,14,0.8,108,25,0.07
Coimbatore_SIDCO,10.95,76.96,2026-12-21,41,58,14,9,0.4,96,18,0.05`;

export default function Methodology({ aqiData, fireData, satData, groundApi, onRefresh, isRefreshing }) {
  const mm = aqiData?.modelMetrics;
  const raw = mm?.models?.rawAod;
  const pblh = mm?.models?.pblhCorrectedAod;
  const full = mm?.models?.fullMultivariate;
  const gData = groundApi?.data;
  const fileInputRef = useRef(null);
  const [uploadMsg, setUploadMsg] = useState('');
  const [pyMetrics, setPyMetrics] = useState(null);
  const [multiTarget, setMultiTarget] = useState(null);

  useEffect(() => {
    fetch('/data/multi_target_evaluation.json')
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (d) setMultiTarget(d); })
      .catch(() => {});
    fetch('/data/offline_pipeline_summary.json')
      .then(r => (r.ok ? r.json() : Promise.reject()))
      .then(d => setPyMetrics(d.evaluation ? { ...d.evaluation, mode: d.mode } : null))
      .catch(() => {
        fetch('/data/model_metrics.json')
          .then(r => (r.ok ? r.json() : null))
          .then(d => { if (d) setPyMetrics(d); })
          .catch(() => {});
      });
  }, []);

  const sources = [
    ...(aqiData?.sources || []),
    ...(fireData?.sources || []).filter(s => s.id !== 'cams-hcho'),
    ...(satData?.products ? [{ id: 's5p-tropomi', name: 'ESA Copernicus Sentinel-5P NRTI L2 Catalog', status: 'live', count: satData.products.reduce((s, p) => s + (p.passes?.length || 0), 0) }] : []),
    ...(gData?.sources || []),
  ];

  const handleCsvUpload = async e => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadMsg('Uploading...');
    try {
      const csvText = await file.text();
      const res = await fetch('/api/ground-stations/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csvText, filename: file.name }),
      });
      const text = await res.text();
      let json;
      try {
        json = JSON.parse(text);
      } catch {
        throw new Error(`HTTP ${res.status}: expected JSON response from upload endpoint`);
      }
      if (!res.ok) throw new Error(json.error || 'Upload failed');
      setUploadMsg(`Loaded ${json.count} physical stations from ${file.name}`);
      await groundApi?.refetch(true);
    } catch (err) {
      setUploadMsg(`Error: ${err.message}`);
    } finally {
      e.target.value = '';
    }
  };

  const handleClearCsv = async () => {
    await fetch('/api/ground-stations/upload', { method: 'DELETE' });
    setUploadMsg('Cleared uploaded stations');
    await groundApi?.refetch(true);
  };

  const handleDownloadSample = () => {
    const blob = new Blob([SAMPLE_CPCB_CSV], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'cpcb_sample_template.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  const steps = [
    {
      num: '01', icon: '🛰',
      title: 'Live Satellite & Model Ingestion',
      desc: 'Backend fetches real-time Open-Meteo Copernicus CAMS pollutants (PM₂.₅, PM₁₀, CO, NO₂, SO₂, O₃, AOD, Dust, HCHO) plus NASA FIRMS NOAA-20/21 VIIRS & MODIS active fires.',
    },
    {
      num: '02', icon: '⚗',
      title: 'Real PBLH Physics Correction',
      desc: 'Uses actual hourly boundary_layer_height (PBLH in meters) from Open-Meteo Weather to compute AOD / max(PBLH_km, 0.15) — separating column loading from surface trapping.',
    },
    {
      num: '03', icon: '📊',
      title: 'Official Indian CPCB NAQI',
      desc: 'Applies CPCB sub-index breakpoint formulas across PM₂.₅, PM₁₀, NO₂, SO₂, CO (mg/m³), and O₃. Overall AQI is the max sub-index, and the dominant pollutant is tracked per cell.',
    },
    {
      num: '04', icon: '🤖',
      title: 'Live 5-Fold CV Evaluation',
      desc: 'Runs deterministic 5-fold cross-validated Ridge regression directly on paired live hourly grid observations — comparing Raw AOD vs PBLH-Corrected AOD vs Full Multi-Feature model.',
    },
    {
      num: '05', icon: '🔥',
      title: 'True HCHO Z-Score Hotspots',
      desc: 'Computes 7-day per-cell mean and standard deviation of CAMS formaldehyde. Cells with z ≥ +1.15σ and HCHO ≥ 5 µg/m³ are flagged alongside live FIRMS FRP fire detections.',
    },
  ];

  return (
    <div className="method-page animate-in">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 16, marginBottom: 32 }}>
        <div>
          <div className="hero-eyebrow">▸ View 03 — Real Architecture &amp; Live Validation</div>
          <h1 className="method-title">Pipeline, Data Sources &amp; Live Model Metrics</h1>
          <p className="method-sub" style={{ marginBottom: 0 }}>
            Every metric below is computed directly from the live fetched observations — zero hardcoded accuracy claims.
          </p>
        </div>
        <button className="refresh-btn" onClick={onRefresh} disabled={isRefreshing}>
          <span className={isRefreshing ? 'spin' : ''}>↻</span> Re-run Live Sync
        </button>
      </div>

      {/* Pipeline steps */}
      <div className="method-steps">
        {steps.map((s, i) => (
          <div className="method-step" key={s.num}>
            <div className="step-number">STEP {s.num}</div>
            <div className="step-icon">{s.icon}</div>
            <div className="step-title">{s.title}</div>
            <div className="step-desc">{s.desc}</div>
            {i < steps.length - 1 && <div className="step-arrow">›</div>}
          </div>
        ))}
      </div>

      {/* Live Model Validation */}
      <div className="spec-panel">
        <div className="spec-title">
          Live 5-Fold Cross-Validation — Target: {mm?.target || 'Surface PM₂.₅ (µg/m³)'}
          {mm?.sampleCount ? ` · n = ${mm.sampleCount} paired observations` : ''}
        </div>

        {mm?.available ? (
          <>
            <div className="model-compare-grid">
              {[
                { title: 'Baseline: Raw AOD Only', m: raw, accent: '#8baac8' },
                { title: 'Physics: AOD / PBLH Only', m: pblh, accent: '#00e5cc', delta: mm.rmseDeltaPblhVsRawPct },
                { title: 'Full Multi-Feature Ridge', m: full, accent: '#3b9eff', delta: mm.rmseDeltaFullVsRawPct },
              ].map(card => (
                <div className="model-card" key={card.title} style={{ borderColor: `${card.accent}44` }}>
                  <div className="model-card-title" style={{ color: card.accent }}>{card.title}</div>
                  <div className="model-metrics-row">
                    <div><span>RMSE</span><strong>{card.m.rmse}</strong></div>
                    <div><span>MAE</span><strong>{card.m.mae}</strong></div>
                    <div><span>R²</span><strong>{card.m.r2}</strong></div>
                    <div><span>R</span><strong>{card.m.r}</strong></div>
                  </div>
                  {typeof card.delta === 'number' && (
                    <div
                      className="model-delta"
                      style={{ color: card.delta >= 0 ? '#00e5cc' : '#ff9100' }}
                    >
                      {card.delta >= 0
                        ? `↓ ${card.delta}% lower RMSE vs Raw AOD`
                        : `↑ ${Math.abs(card.delta)}% higher RMSE vs Raw AOD`}
                    </div>
                  )}
                </div>
              ))}
            </div>

            {/* Feature importance */}
            <div style={{ marginTop: 24 }}>
              <div className="spec-item-label" style={{ marginBottom: 10 }}>
                Standardized Feature Importance (Full Model)
              </div>
              <div className="fi-list">
                {mm.featureImportance.map(fi => (
                  <div className="fi-row" key={fi.feature}>
                    <span className="fi-name">{fi.feature}</span>
                    <div className="fi-bar-bg">
                      <div className="fi-bar-fill" style={{ width: `${Math.min(fi.importance * 2, 100)}%` }} />
                    </div>
                    <span className="fi-pct">{fi.importance}%</span>
                  </div>
                ))}
              </div>
            </div>

            <div style={{ marginTop: 14, fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
              Note: This live ablation validates the relationship between CAMS column AOD, ERA5/NWP PBLH, and surface PM₂.₅
              on the active region&apos;s paired hourly grid. For offline XGBoost/RandomForest training against CPCB ground stations,
              run <code>python training.py --fetch-live</code> or <code>--data-dir ./raw</code>.
            </div>
          </>
        ) : (
          <div style={{ color: 'var(--text-secondary)', fontSize: 13 }}>
            Waiting for live paired observations to compute cross-validated model metrics...
          </div>
        )}
      </div>

      {/* Physical CPCB Ground-Truth Validation & CSV Upload */}
      <div className="spec-panel" style={{ marginTop: 24 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12, marginBottom: 14 }}>
          <div className="spec-title" style={{ marginBottom: 0 }}>
            Physical CPCB Ground-Truth Stations &amp; Validation
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              style={{ display: 'none' }}
              onChange={handleCsvUpload}
            />
            <button className="refresh-btn" onClick={() => fileInputRef.current?.click()}>
              ⬆ Upload CPCB CSV
            </button>
            <button className="layer-pill" onClick={handleDownloadSample}>
              ⬇ CPCB Template CSV
            </button>
            {gData?.uploadedTotal > 0 && (
              <button className="layer-pill" onClick={handleClearCsv}>
                ✕ Clear Upload
              </button>
            )}
          </div>
        </div>

        {uploadMsg && (
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--accent-cyan)', marginBottom: 10 }}>
            {uploadMsg}
          </div>
        )}

        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 14, fontFamily: 'var(--font-mono)', fontSize: 11 }}>
          <span className={`src-badge ${gData?.configuredKeys?.openaq ? 'live' : 'err'}`}>
            OPENAQ_API_KEY: {gData?.configuredKeys?.openaq ? 'SET' : 'NOT SET'}
          </span>
          <span className={`src-badge ${gData?.configuredKeys?.waqi ? 'live' : 'err'}`}>
            WAQI_TOKEN: {gData?.configuredKeys?.waqi ? 'SET' : 'NOT SET'}
          </span>
          <span className={`src-badge ${gData?.pairedCount > 0 ? 'live' : 'err'}`}>
            PAIRED STATIONS IN REGION: {gData?.pairedCount ?? 0}
          </span>
        </div>

        {gData?.pairedCount > 0 ? (
          <>
            <div className="model-compare-grid" style={{ marginBottom: 16 }}>
              {gData.metrics?.pm25 && (
                <div className="model-card" style={{ borderColor: 'rgba(0,229,204,0.4)' }}>
                  <div className="model-card-title" style={{ color: 'var(--accent-cyan)' }}>
                    Ground-Truth PM₂.₅ Validation (n = {gData.metrics.pm25.n})
                  </div>
                  <div className="model-metrics-row">
                    <div><span>RMSE</span><strong>{gData.metrics.pm25.rmse}</strong></div>
                    <div><span>MAE</span><strong>{gData.metrics.pm25.mae}</strong></div>
                    <div><span>Bias</span><strong>{gData.metrics.pm25.bias}</strong></div>
                    <div><span>R²</span><strong>{gData.metrics.pm25.r2 ?? '—'}</strong></div>
                  </div>
                </div>
              )}
              {gData.metrics?.aqi && (
                <div className="model-card" style={{ borderColor: 'rgba(59,158,255,0.4)' }}>
                  <div className="model-card-title" style={{ color: 'var(--accent-blue)' }}>
                    Ground-Truth CPCB AQI Validation (n = {gData.metrics.aqi.n})
                  </div>
                  <div className="model-metrics-row">
                    <div><span>RMSE</span><strong>{gData.metrics.aqi.rmse}</strong></div>
                    <div><span>MAE</span><strong>{gData.metrics.aqi.mae}</strong></div>
                    <div><span>Bias</span><strong>{gData.metrics.aqi.bias}</strong></div>
                    <div><span>R²</span><strong>{gData.metrics.aqi.r2 ?? '—'}</strong></div>
                  </div>
                </div>
              )}
            </div>
            <div style={{ overflowX: 'auto' }}>
              <table className="cities-table">
                <thead>
                  <tr>
                    <th>Station</th>
                    <th>Source</th>
                    <th>Ground AQI</th>
                    <th>Grid AQI</th>
                    <th>Residual</th>
                    <th>Obs PM₂.₅</th>
                    <th>Grid PM₂.₅</th>
                    <th>Dist</th>
                  </tr>
                </thead>
                <tbody>
                  {gData.stations.map((st, idx) => (
                    <tr key={`${st.station}-${idx}`}>
                      <td><strong>{st.station}</strong></td>
                      <td className="mono-muted">{st.source}</td>
                      <td className="mono-muted" style={{ color: st.color }}>{st.cpcb_aqi}</td>
                      <td className="mono-muted">{st.matched_cell?.cpcb_aqi}</td>
                      <td className="mono-muted">{st.aqi_residual >= 0 ? `+${st.aqi_residual}` : st.aqi_residual}</td>
                      <td className="mono-muted">{st.pm2_5 ?? '—'}</td>
                      <td className="mono-muted">{st.matched_cell?.pm2_5 ?? '—'}</td>
                      <td className="mono-muted">{st.distance_km} km</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            No physical CPCB station feed is active yet for this region. To validate against real ground stations live,
            either set <code>OPENAQ_API_KEY</code> or <code>WAQI_TOKEN</code> in your environment before starting the server,
            drop CPCB CSV files into <code>data/raw/cpcb/</code>, or click <strong>Upload CPCB CSV</strong> above.
          </div>
        )}
      </div>

      {/* Live ESA Copernicus Sentinel-5P TROPOMI L2 Overpasses */}
      {satData?.products && (
        <div className="spec-panel" style={{ marginTop: 24 }}>
          <div className="spec-title">
            Live Sentinel-5P TROPOMI NRTI L2 Overpasses Over {satData.scopeLabel} (Copernicus Data Space)
          </div>
          <div className="sources-table">
            <div className="sources-head">
              <span>Product &amp; Variable</span>
              <span>Latest Overpass (IST)</span>
              <span>Latest Scene ID</span>
              <span>Status</span>
            </div>
            {satData.products.map(p => (
              <div className="sources-row" key={p.code}>
                <span>
                  <strong>{p.variable}</strong>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{p.purpose}</div>
                </span>
                <span className="mono-muted">{p.passes?.[0]?.startIst || '—'}</span>
                <span className="mono-muted" style={{ fontSize: 10, wordBreak: 'break-all' }}>
                  {p.passes?.[0]?.name || 'No recent pass'}
                </span>
                <span>
                  <span className={`src-badge ${p.status === 'live' ? 'live' : 'err'}`}>
                    {p.status === 'live' ? '● LIVE' : '● ERR'}
                  </span>
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Python Pipeline Evaluation & Scientific Plots */}
      {pyMetrics && (
        <div className="spec-panel" style={{ marginTop: 24 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <div className="spec-title" style={{ marginBottom: 0 }}>
              Python ML Pipeline Evaluation (Ridge · Random Forest · XGBoost)
            </div>
            <span className="src-badge live">
              Provenance: {pyMetrics.data_provenance || 'training.py'}
            </span>
          </div>
          <div className="model-compare-grid" style={{ marginBottom: 18 }}>
            {Object.entries(pyMetrics.models || {}).map(([name, m]) => (
              <div className="model-card" key={name} style={{ borderColor: name === pyMetrics.best_model ? 'rgba(0,229,204,0.55)' : 'var(--border)' }}>
                <div className="model-card-title" style={{ color: name === pyMetrics.best_model ? 'var(--accent-cyan)' : 'var(--text-primary)' }}>
                  {name.replace('_', ' ').toUpperCase()} {name === pyMetrics.best_model ? '★ BEST' : ''}
                </div>
                <div className="model-metrics-row">
                  <div><span>RMSE</span><strong>{m.time_split?.rmse ?? '—'}</strong></div>
                  <div><span>MAE</span><strong>{m.time_split?.mae ?? '—'}</strong></div>
                  <div><span>R²</span><strong>{m.time_split?.r2 ?? '—'}</strong></div>
                  <div><span>Bias</span><strong>{m.time_split?.bias ?? '—'}</strong></div>
                </div>
                {m.station_group_cv && (
                  <div style={{ marginTop: 8, fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-secondary)' }}>
                    Station GroupKFold RMSE: {m.station_group_cv.rmse} · R²: {m.station_group_cv.r2}
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="plots-grid">
            {PLOT_CARDS.map(pl => (
              <div className="plot-card" key={pl.file}>
                <div className="plot-title">{pl.title}</div>
                <img
                  src={`/outputs/plots/${pl.file}`}
                  alt={pl.title}
                  loading="lazy"
                  onError={e => { e.currentTarget.style.display = 'none'; }}
                />
              </div>
            ))}
          </div>

          {multiTarget?.targets && (
            <div style={{ marginTop: 20, overflowX: 'auto' }}>
              <div className="spec-item-label" style={{ marginBottom: 8 }}>
                Multi-Target Study-Period Validation (All 6 CPCB Pollutants · Real Data)
              </div>
              <table className="cities-table">
                <thead>
                  <tr>
                    <th>Target</th>
                    <th>n (Stations)</th>
                    <th>Best Model</th>
                    <th>Time-Split R²</th>
                    <th>RMSE</th>
                    <th>MAE</th>
                    <th>Bias</th>
                    <th>Station GroupKFold</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(multiTarget.targets).map(([tgt, info]) => {
                    const bm = info.best_model;
                    const ts = bm ? info.models?.[bm]?.time_split : null;
                    const scv = bm ? info.models?.[bm]?.station_group_cv : null;
                    return (
                      <tr key={tgt}>
                        <td><strong>{tgt.toUpperCase()}</strong></td>
                        <td className="mono-muted">{info.n} ({info.stations})</td>
                        <td className="mono-muted">{bm || '—'}</td>
                        <td className="mono-muted">{ts?.r2 ?? '—'}</td>
                        <td className="mono-muted">{ts?.rmse ?? '—'}</td>
                        <td className="mono-muted">{ts?.mae ?? '—'}</td>
                        <td className="mono-muted">{ts?.bias ?? '—'}</td>
                        <td className="mono-muted">{scv ? `R²=${scv.r2}, RMSE=${scv.rmse}` : 'Need >=3 stations'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* Live Upstream Source Status */}
      <div className="spec-panel" style={{ marginTop: 24 }}>
        <div className="spec-title">
          Live Upstream Data Sources {aqiData?.fetchedAt ? `· Synced ${formatDateTimeIST(aqiData.fetchedAt)} IST` : ''}
        </div>
        <div className="sources-table">
          <div className="sources-head">
            <span>Source</span>
            <span>Feed ID</span>
            <span>Records</span>
            <span>Status</span>
          </div>
          {sources.map(s => (
            <div className="sources-row" key={`${s.id}-${s.name}`}>
              <span>{s.name}</span>
              <span className="mono-muted">{s.id}</span>
              <span className="mono-muted">{s.count ?? 0}</span>
              <span>
                <span className={`src-badge ${s.status === 'live' ? 'live' : 'err'}`}>
                  {s.status === 'live' ? '● LIVE' : '● ERROR'}
                </span>
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Transparent Limitations */}
      <div className="spec-panel" style={{ marginTop: 24 }}>
        <div className="spec-title">Scientific Honesty &amp; Current Scope</div>
        <div className="spec-grid">
          <div className="spec-item">
            <div className="spec-item-label">Air Quality &amp; HCHO Source</div>
            <div className="spec-item-text">
              Real-time gridded fields come from Open-Meteo&apos;s Copernicus CAMS global atmospheric model (no key required),
              not direct CPCB physical station gauges.
            </div>
          </div>
          <div className="spec-item">
            <div className="spec-item-label">Active Fire Detections</div>
            <div className="spec-item-text">
              Direct NASA FIRMS NRT South Asia 7-day CSV feeds (NOAA-20 VIIRS, NOAA-21 VIIRS, MODIS C6.1, Suomi-NPP VIIRS)
              filtered to the active region bounding box.
            </div>
          </div>
          <div className="spec-item">
            <div className="spec-item-label">Spatial Grid Resolution</div>
            <div className="spec-item-text">
              Punjab uses 6×6 (36 cells), NW India 7×7 (49 cells), Tamil Nadu 7×6 (42 cells), and All India 7×7 (49 cells) —
              balancing fast live response with national &amp; regional plume visibility.
            </div>
          </div>
          <div className="spec-item">
            <div className="spec-item-label">Caching Policy</div>
            <div className="spec-item-text">
              Backend caches upstream responses for 10 minutes in memory to stay polite to open APIs. Use the Refresh button
              anytime to bypass cache and force a live pull.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
