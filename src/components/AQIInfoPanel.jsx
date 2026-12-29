import { useEffect, useRef, useState } from 'react';
import { getAqiCategory, AQI_SCALE } from '../utils';

function Sparkline({ trend, color }) {
  const canvasRef = useRef(null);
  const [hoverIdx, setHoverIdx] = useState(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !trend?.length) return;
    const ctx = canvas.getContext('2d');
    const W = canvas.width;
    const H = canvas.height;
    const vals = trend.map(t => t.aqi);
    const max = Math.max(...vals, 50);
    const min = Math.min(...vals, 0);
    const range = Math.max(max - min, 20);

    ctx.clearRect(0, 0, W, H);

    // Subtle grid lines
    ctx.strokeStyle = 'rgba(99,179,237,0.08)';
    ctx.lineWidth = 1;
    [0.25, 0.5, 0.75].forEach(f => {
      ctx.beginPath();
      ctx.moveTo(0, f * H);
      ctx.lineTo(W, f * H);
      ctx.stroke();
    });

    const grad = ctx.createLinearGradient(0, 0, 0, H);
    grad.addColorStop(0, color + '55');
    grad.addColorStop(1, color + '00');

    const xs = trend.map((_, i) => (i / Math.max(trend.length - 1, 1)) * (W - 8) + 4);
    const ys = vals.map(v => H - ((v - min) / range) * (H - 14) - 6);

    ctx.beginPath();
    ctx.moveTo(xs[0], ys[0]);
    for (let i = 1; i < trend.length; i++) {
      const cpx = (xs[i - 1] + xs[i]) / 2;
      ctx.bezierCurveTo(cpx, ys[i - 1], cpx, ys[i], xs[i], ys[i]);
    }
    ctx.lineTo(xs[xs.length - 1], H);
    ctx.lineTo(xs[0], H);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(xs[0], ys[0]);
    for (let i = 1; i < trend.length; i++) {
      const cpx = (xs[i - 1] + xs[i]) / 2;
      ctx.bezierCurveTo(cpx, ys[i - 1], cpx, ys[i], xs[i], ys[i]);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.shadowBlur = 8;
    ctx.shadowColor = color;
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Peak marker
    const peakIdx = vals.indexOf(Math.max(...vals));
    ctx.beginPath();
    ctx.arc(xs[peakIdx], ys[peakIdx], 3.5, 0, Math.PI * 2);
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Hover guide
    if (hoverIdx !== null && xs[hoverIdx] !== undefined) {
      ctx.beginPath();
      ctx.moveTo(xs[hoverIdx], 0);
      ctx.lineTo(xs[hoverIdx], H);
      ctx.strokeStyle = 'rgba(0,229,204,0.45)';
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.beginPath();
      ctx.arc(xs[hoverIdx], ys[hoverIdx], 4.5, 0, Math.PI * 2);
      ctx.fillStyle = '#00e5cc';
      ctx.fill();
    }
  }, [trend, color, hoverIdx]);

  const handleMove = e => {
    if (!trend?.length) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 1);
    setHoverIdx(Math.round(frac * (trend.length - 1)));
  };

  const activePt = hoverIdx !== null ? trend?.[hoverIdx] : null;

  return (
    <div style={{ position: 'relative' }}>
      <canvas
        ref={canvasRef}
        width={280}
        height={78}
        style={{ width: '100%', height: 78, display: 'block', cursor: 'crosshair' }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
      />
      {activePt && (
        <div className="spark-hover-readout">
          <span>{activePt.label}</span>
          <strong style={{ color: getAqiCategory(activePt.aqi).color }}>AQI {activePt.aqi}</strong>
          <span>PM₂.₅ {activePt.pm2_5}</span>
          <span>PBLH {activePt.pblh_m}m</span>
        </div>
      )}
    </div>
  );
}

export default function AQIInfoPanel({
  avgAqi,
  dominantPollutant,
  pollutants,
  trend24h,
  selectedCell,
  onClearCell,
  scopeLabel,
}) {
  const isCell = Boolean(selectedCell);
  const aqi = isCell ? selectedCell.cpcb_aqi : (avgAqi ?? 0);
  const cat = getAqiCategory(aqi);
  const dom = isCell ? selectedCell.dominant_pollutant : (dominantPollutant || 'PM2.5');
  const pSrc = isCell ? selectedCell : pollutants;

  const rows = [
    { key: 'PM₂.₅', val: pSrc?.pm2_5 ?? '—',     unit: 'µg/m³', max: 250, refAqi: (pSrc?.pm2_5 ?? 0) * 2.1 },
    { key: 'PM₁₀',  val: pSrc?.pm10 ?? '—',      unit: 'µg/m³', max: 350, refAqi: (pSrc?.pm10 ?? 0) * 1.1 },
    { key: 'CO',    val: pSrc?.co_mg_m3 ?? '—',  unit: 'mg/m³', max: 10,  refAqi: (pSrc?.co_mg_m3 ?? 0) * 35 },
    { key: 'SO₂',   val: pSrc?.so2 ?? '—',       unit: 'µg/m³', max: 160, refAqi: (pSrc?.so2 ?? 0) * 1.25 },
    { key: 'NO₂',   val: pSrc?.no2 ?? '—',       unit: 'µg/m³', max: 180, refAqi: (pSrc?.no2 ?? 0) * 1.25 },
    { key: 'O₃',    val: pSrc?.o3 ?? '—',        unit: 'µg/m³', max: 240, refAqi: (pSrc?.o3 ?? 0) * 1.15 },
    { key: 'NH₃',   val: pSrc?.nh3 ?? 'n/a',     unit: pSrc?.nh3 != null ? 'µg/m³' : '(CPCB)', max: 400, refAqi: (pSrc?.nh3 ?? 0) * 0.25 },
    { key: 'Pb',    val: 'n/a',                  unit: '(lab)', max: 1.5, refAqi: 0 },
    { key: 'Dust',  val: pSrc?.dust ?? '—',      unit: 'µg/m³', max: 200, refAqi: (pSrc?.dust ?? 0) * 1.0 },
    { key: 'HCHO',  val: pSrc?.hcho ?? '—',      unit: 'µg/m³', max: 25,  refAqi: (pSrc?.hcho ?? 0) * 14 },
  ];

  const firstLabel = trend24h?.[0]?.label || '-24h';
  const midLabel = trend24h?.[Math.floor((trend24h.length - 1) / 2)]?.label || '-12h';
  const lastLabel = trend24h?.[trend24h.length - 1]?.label || 'Now';

  return (
    <div className="aqi-info-panel">
      {/* Header */}
      <div className="aip-header">
        <div className="aip-header-left">
          <span className="aip-icon">🌫</span>
          <div>
            <div className="aip-title">
              {isCell ? 'Selected Grid Cell' : 'Indian CPCB AQI'}
            </div>
            <div className="aip-subtitle">
              {isCell
                ? `${selectedCell.lat.toFixed(2)}°N, ${selectedCell.lon.toFixed(2)}°E`
                : `${scopeLabel || 'Punjab'} · Live Mean`}
            </div>
          </div>
        </div>
        {isCell ? (
          <button className="aip-reset-btn" onClick={onClearCell}>
            All cells
          </button>
        ) : (
          <span className="aip-dom-chip">Dominant: {dom}</span>
        )}
      </div>

      {/* Big AQI Number */}
      <div className="aip-score-row">
        <div className="aip-score" style={{ color: cat.color }}>{aqi}</div>
        <div>
          <div
            className="aip-badge"
            style={{ background: cat.color + '22', border: `1.5px solid ${cat.color}`, color: cat.color }}
          >
            {cat.label}
          </div>
          {isCell && (
            <div style={{ fontSize: 10, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 4 }}>
              Dominant: {dom} · PBLH {selectedCell.pblh_m}m
            </div>
          )}
        </div>
      </div>

      {/* Extra physics mini-row when a cell is selected */}
      {isCell && (
        <div className="aip-physics-row">
          <div>
            <span>AOD</span>
            <strong>{selectedCell.aod}</strong>
          </div>
          <div>
            <span>AOD/PBLH</span>
            <strong>{selectedCell.pblh_corrected_aod}</strong>
          </div>
          <div>
            <span>Precip / Cloud</span>
            <strong>{selectedCell.precipitation_mm ?? 0}mm / {selectedCell.cloud_cover_pct ?? 0}%</strong>
          </div>
        </div>
      )}

      {/* Live Pollutants */}
      <div className="aip-divider" />
      <div className="aip-pollutants">
        {rows.map(p => {
          const num = Number(p.val);
          const pct = Number.isFinite(num) ? Math.min((num / p.max) * 100, 100) : 0;
          const pCat = getAqiCategory(p.refAqi);
          return (
            <div className="aip-poll-row" key={p.key}>
              <div className="aip-poll-name">{p.key}</div>
              <div className="aip-poll-val">
                <strong>{p.val}</strong>
                <span className="aip-poll-unit">{p.unit}</span>
              </div>
              <div className="aip-poll-bar-bg">
                <div
                  className="aip-poll-bar-fill"
                  style={{ width: `${pct}%`, background: pCat.color }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Live 24hr Trend */}
      <div className="aip-divider" />
      <div className="aip-trend-title">
        Live CPCB AQI Trend · Last 24h (Region Center)
      </div>
      <div className="aip-trend-labels">
        <span>{firstLabel}</span>
        <span>{midLabel}</span>
        <span>{lastLabel}</span>
      </div>
      <div className="aip-sparkline-wrap">
        <Sparkline trend={trend24h} color={cat.color} />
      </div>

      {/* AQI color bar */}
      <div className="aip-color-scale" style={{ marginBottom: 14 }}>
        {AQI_SCALE.map(s => (
          <div key={s.label} className="aip-scale-seg" style={{ background: s.color }}>
            <span className="aip-scale-lbl">{s.min}</span>
          </div>
        ))}
      </div>

      <div className="aip-source-foot">
        Source: Open-Meteo / Copernicus CAMS (Model Data) · CPCB NAQI
      </div>
    </div>
  );
}
