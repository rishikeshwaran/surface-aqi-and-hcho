import { useEffect, useRef, useState, useMemo, useCallback } from 'react';
import L from 'leaflet';
import { formatDateDisplay, frpColor, speedColor } from '../utils';

function indexByDate(rows, key = 'date') {
  const idx = {};
  rows.forEach(r => {
    const d = r[key];
    if (!d) return;
    if (!idx[d]) idx[d] = [];
    idx[d].push(r);
  });
  return idx;
}

function makeFireIcon(frp) {
  const size = Math.min(Math.max(8 + Math.sqrt(Number(frp) || 1) * 1.1, 8), 22);
  const col = frpColor(frp);
  return L.divIcon({
    html: `<div style="
      width:${size}px;height:${size}px;border-radius:50%;
      background:radial-gradient(circle,#fff2b2,${col});
      box-shadow:0 0 ${Math.round(size * 0.8)}px 2px ${col}aa;
      border:1px solid ${col};
      animation:fire-pulse 1.3s ease-in-out infinite alternate;
    "></div>`,
    className: 'fire-icon',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
  });
}

function makeHchoIcon(row) {
  const isHot = row.is_hotspot === 1;
  const r = isHot
    ? Math.min(Math.max(10 + row.hcho_zscore * 6, 10), 28)
    : Math.min(Math.max(5 + (row.hcho / 15) * 8, 5), 14);
  const opacity = isHot ? Math.min(0.45 + row.hcho_zscore * 0.14, 0.85) : 0.25;
  return L.divIcon({
    html: `<div style="
      width:${r * 2}px;height:${r * 2}px;border-radius:50%;
      background:radial-gradient(circle,rgba(180,111,255,${opacity}),rgba(98,0,234,0.08));
      box-shadow:${isHot ? `0 0 ${r}px ${r / 3}px rgba(180,111,255,0.55)` : 'none'};
      border:${isHot ? '1.5px solid rgba(212,165,255,0.8)' : '1px dashed rgba(180,111,255,0.35)'};
    "></div>`,
    className: 'hcho-icon',
    iconSize: [r * 2, r * 2],
    iconAnchor: [r, r],
  });
}

function makeWindArrowIcon(f) {
  const color = speedColor(f.speed_ms);
  return L.divIcon({
    html: `<div style="
      color:${color};font-size:18px;font-weight:700;line-height:1;
      transform:rotate(${f.to_deg}deg);opacity:0.7;text-shadow:0 0 6px #000;
    ">↑</div>`,
    className: '',
    iconSize: [18, 18],
    iconAnchor: [9, 9],
  });
}

const SOURCE_FILTERS = [
  { id: 'ALL', label: 'All Satellites' },
  { id: 'N20', label: 'NOAA-20 VIIRS' },
  { id: 'N21', label: 'NOAA-21 VIIRS' },
  { id: 'MODIS', label: 'MODIS C6.1' },
];

const SCOPE_VIEW = {
  punjab:       { name: 'Punjab',     center: [31.1, 75.3],  zoom: 7 },
  'nw-india':   { name: 'NW India',   center: [30.3, 75.8],  zoom: 6 },
  'tamil-nadu': { name: 'Tamil Nadu', center: [10.95, 78.4], zoom: 7 },
  'all-india':  { name: 'All India',  center: [21.5, 79.0],  zoom: 5 },
};

export default function FireHCHOMap({ api, scope }) {
  const { data, loading, error, refetch } = api;
  const dates = data?.dates || [];
  const firesRaw = data?.fires || [];
  const hchoRaw = data?.hcho || [];
  const windField = data?.windField || [];
  const bounds = data?.bounds;
  const stats = data?.stats;

  const mapRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const fireLayerRef = useRef(L.layerGroup());
  const hchoLayerRef = useRef(L.layerGroup());
  const windLayerRef = useRef(L.layerGroup());
  const animRef = useRef(null);

  const [dateIdx, setDateIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1100);
  const [sourceFilter, setSourceFilter] = useState('ALL');
  const [showWind, setShowWind] = useState(true);
  const [showAllHcho, setShowAllHcho] = useState(false);
  const [s5pDbscan, setS5pDbscan] = useState(null);

  useEffect(() => {
    fetch('/data/s5p_hcho_dbscan_hotspots.json')
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (d) setS5pDbscan(d); })
      .catch(() => {});
  }, []);

  // Jump to peak fire date when live data loads
  useEffect(() => {
    if (!dates.length) return;
    if (stats?.peakFireDate) {
      const idx = dates.indexOf(stats.peakFireDate);
      if (idx !== -1) {
        setDateIdx(idx);
        return;
      }
    }
    setDateIdx(dates.length - 1);
  }, [dates.length, stats?.peakFireDate]);

  const filteredFires = useMemo(
    () => (sourceFilter === 'ALL' ? firesRaw : firesRaw.filter(f => f.source === sourceFilter)),
    [firesRaw, sourceFilter]
  );

  const firesByDate = useMemo(() => indexByDate(filteredFires), [filteredFires]);
  const hchoByDate = useMemo(() => indexByDate(hchoRaw), [hchoRaw]);

  const currentDate = dates[dateIdx] || '';
  const todayFires = firesByDate[currentDate] || [];
  const todayHchoAll = hchoByDate[currentDate] || [];
  const todayHchoHotspots = todayHchoAll.filter(r => r.is_hotspot === 1);
  const todayFrp = todayFires.reduce((s, f) => s + (Number(f.frp) || 0), 0);
  const peakTodayHcho = todayHchoAll.length
    ? Math.max(...todayHchoAll.map(r => Number(r.hcho) || 0)).toFixed(1)
    : '—';

  // Init map
  useEffect(() => {
    if (mapInstanceRef.current || !mapRef.current) return;
    const view = SCOPE_VIEW[scope] || SCOPE_VIEW.punjab;
    const map = L.map(mapRef.current, {
      center: view.center,
      zoom: view.zoom,
      zoomControl: false,
      attributionControl: false,
      minZoom: 5,
    });
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}', {
      maxZoom: 16,
      attribution: 'Tiles © Esri',
    }).addTo(map);
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}', {
      maxZoom: 16,
      opacity: 0.9,
    }).addTo(map);
    L.control.zoom({ position: 'topright' }).addTo(map);
    hchoLayerRef.current.addTo(map);
    windLayerRef.current.addTo(map);
    fireLayerRef.current.addTo(map);
    mapInstanceRef.current = map;

    setTimeout(() => map.invalidateSize(), 60);
    return () => {
      map.remove();
      mapInstanceRef.current = null;
      fireLayerRef.current = L.layerGroup();
      hchoLayerRef.current = L.layerGroup();
      windLayerRef.current = L.layerGroup();
    };
  }, [scope]);

  // Fit bounds when ready
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !bounds) return;
    map.fitBounds(
      L.latLngBounds([bounds.latMin - 0.1, bounds.lonMin - 0.1], [bounds.latMax + 0.1, bounds.lonMax + 0.1]),
      { padding: [20, 20] }
    );
  }, [bounds]);

  // Render wind arrows
  useEffect(() => {
    windLayerRef.current.clearLayers();
    if (!showWind || !windField.length) return;
    windField.forEach((f, i) => {
      if (scope === 'nw-india' && i % 2 === 1) return;
      const m = L.marker([f.lat, f.lon], { icon: makeWindArrowIcon(f), interactive: false });
      windLayerRef.current.addLayer(m);
    });
  }, [showWind, windField, scope]);

  // Render daily live fires + HCHO cells
  useEffect(() => {
    fireLayerRef.current.clearLayers();
    hchoLayerRef.current.clearLayers();
    if (!currentDate) return;

    const hchoToShow = showAllHcho ? todayHchoAll : todayHchoHotspots;
    hchoToShow.forEach(r => {
      const m = L.marker([r.lat, r.lon], { icon: makeHchoIcon(r) });
      const sign = r.hcho_zscore >= 0 ? '+' : '';
      const dSign = r.hcho_delta >= 0 ? '+' : '';
      m.bindPopup(
        `<div class="custom-tooltip">
          <div style="color:#b46fff;font-size:15px;font-weight:700">${r.is_hotspot ? '☁ HCHO Hotspot' : '☁ HCHO Cell'}</div>
          <div class="tooltip-row"><span class="tooltip-key">DATE</span><span class="tooltip-val">${r.date}</span></div>
          <div class="tooltip-row"><span class="tooltip-key">MEAN</span><span class="tooltip-val">${r.hcho} µg/m³</span></div>
          <div class="tooltip-row"><span class="tooltip-key">BASE</span><span class="tooltip-val">${r.baseline} µg/m³</span></div>
          <div class="tooltip-row"><span class="tooltip-key">DELTA</span><span class="tooltip-val">${dSign}${r.hcho_delta} µg/m³</span></div>
          <div class="tooltip-row"><span class="tooltip-key">Z-SCORE</span><span class="tooltip-val">${sign}${r.hcho_zscore}σ</span></div>
          ${r.likely_source ? `<div class="tooltip-row"><span class="tooltip-key">SOURCE</span><span class="tooltip-val">${r.likely_source}</span></div>` : ''}
          ${r.nearest_fire_km != null ? `<div class="tooltip-row"><span class="tooltip-key">FIRE</span><span class="tooltip-val">${r.nearest_fire_km} km (${r.nearest_fire_lag_days}d prior)</span></div>` : ''}
        </div>`,
        { className: 'leaflet-popup-no-style' }
      );
      hchoLayerRef.current.addLayer(m);
    });

    todayFires.forEach(f => {
      const m = L.marker([f.lat, f.lon], { icon: makeFireIcon(f.frp) });
      m.bindPopup(
        `<div class="custom-tooltip">
          <div style="color:${frpColor(f.frp)};font-size:15px;font-weight:700">🔥 Active Fire</div>
          <div class="tooltip-row"><span class="tooltip-key">SAT</span><span class="tooltip-val">${f.source} (${f.satellite})</span></div>
          <div class="tooltip-row"><span class="tooltip-key">DATE</span><span class="tooltip-val">${f.date}</span></div>
          <div class="tooltip-row"><span class="tooltip-key">TIME</span><span class="tooltip-val">${String(f.time_utc).padStart(4, '0')} UTC</span></div>
          <div class="tooltip-row"><span class="tooltip-key">FRP</span><span class="tooltip-val">${f.frp} MW</span></div>
          <div class="tooltip-row"><span class="tooltip-key">CONF</span><span class="tooltip-val">${String(f.confidence).toUpperCase()}</span></div>
          <div class="tooltip-row"><span class="tooltip-key">PASS</span><span class="tooltip-val">${f.daynight === 'D' ? 'Day' : f.daynight === 'N' ? 'Night' : '—'}</span></div>
        </div>`,
        { className: 'leaflet-popup-no-style' }
      );
      fireLayerRef.current.addLayer(m);
    });
  }, [currentDate, todayFires, todayHchoAll, todayHchoHotspots, showAllHcho]);

  // Animation loop
  const tick = useCallback(() => {
    setDateIdx(i => {
      if (!dates.length) return 0;
      return i >= dates.length - 1 ? 0 : i + 1;
    });
  }, [dates.length]);

  useEffect(() => {
    if (playing && dates.length > 1) {
      animRef.current = setInterval(tick, speed);
    } else {
      clearInterval(animRef.current);
    }
    return () => clearInterval(animRef.current);
  }, [playing, speed, tick, dates.length]);

  return (
    <div>
      {/* Hero */}
      <div className="hero">
        <div className="hero-eyebrow">▸ View 02 — Live Satellite Fire → HCHO Transport Chain</div>
        <h1 className="hero-title">Active Fires &amp; <span>Formaldehyde Hotspots</span></h1>
        <p className="hero-statement">
          Real 7-day satellite active fire detections from <strong>NASA FIRMS</strong> (NOAA-20 VIIRS, NOAA-21 VIIRS, MODIS C6.1)
          overlaid with <strong>CAMS model data</strong> formaldehyde (HCHO) z-score anomalies and live <strong>10m wind arrows</strong>.
          Actual <strong>Sentinel-5P TROPOMI DBSCAN</strong> clusters for both 2025–2026 study periods are shown below.
        </p>
      </div>

      {error && (
        <div className="error-banner">
          <span>⚠ Live FIRMS/HCHO error: {error}</span>
          <button onClick={() => refetch(true)}>Retry now</button>
        </div>
      )}

      {/* Summary strip */}
      <div className="stat-cards section-gap">
        <div className="stat-card">
          <div className="stat-card-label">Total Fires (7d)</div>
          <div className="stat-card-value" style={{ color: '#ff5200' }}>{stats?.totalFires ?? '—'}</div>
          <div className="stat-card-sub">
            {stats?.peakFireDate ? `Peak: ${formatDateDisplay(stats.peakFireDate)} (${stats.peakFireCount})` : 'Loading...'}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">Total Fire Power</div>
          <div className="stat-card-value" style={{ color: '#ff9100' }}>{stats?.totalFrp ?? '—'}</div>
          <div className="stat-card-sub">MW · Avg {stats?.avgFrp ?? 0} MW/fire</div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">HCHO Hotspot Days</div>
          <div className="stat-card-value" style={{ color: 'var(--accent-violet)' }}>{stats?.hotspotCellDays ?? '—'}</div>
          <div className="stat-card-sub">z-score ≥ +1.15σ (≥5 µg/m³)</div>
        </div>
        <div className="stat-card">
          <div className="stat-card-label">Advection Wind</div>
          <div className="stat-card-value" style={{ color: 'var(--accent-cyan)' }}>
            {data?.windSummary ? `${data.windSummary.avgSpeedMs} m/s` : '—'}
          </div>
          <div className="stat-card-sub">
            {data?.windSummary ? `Pushing toward ${data.windSummary.toDirLabel}` : 'Live 10m wind'}
          </div>
        </div>
      </div>

      {/* Map */}
      <div className="map-section section-gap">
        <div className="map-container">
          <div className="map-inner" style={{ height: 520 }} ref={mapRef} />

          {loading && !data && (
            <div className="map-loading-overlay">
              <span className="map-loading-text">FETCHING NASA FIRMS &amp; CAMS HCHO...</span>
            </div>
          )}

          {/* Top overlay bar */}
          <div className="map-toggle-bar" style={{ flexWrap: 'wrap', maxWidth: '88%' }}>
            <div className="layer-pills">
              {SOURCE_FILTERS.map(sf => (
                <button
                  key={sf.id}
                  className={`layer-pill${sourceFilter === sf.id ? ' active' : ''}`}
                  onClick={() => setSourceFilter(sf.id)}
                >
                  {sf.label}
                </button>
              ))}
            </div>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={showWind}
                onChange={e => setShowWind(e.target.checked)}
                style={{ accentColor: 'var(--accent-cyan)' }}
              />
              <span>Wind</span>
            </label>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={showAllHcho}
                onChange={e => setShowAllHcho(e.target.checked)}
                style={{ accentColor: 'var(--accent-violet)' }}
              />
              <span>All HCHO Cells</span>
            </label>
          </div>

          {/* Legend */}
          <div className="legend-panel">
            <div className="legend-title">Satellite Layer Key</div>
            <div className="legend-row">
              <div style={{ width: 12, height: 12, borderRadius: '50%', background: '#ff5200', boxShadow: '0 0 6px #ff5200', flexShrink: 0 }} />
              <span className="legend-label">FIRMS Fire (size ∝ FRP)</span>
            </div>
            <div className="legend-row">
              <div style={{ width: 14, height: 14, borderRadius: '50%', background: 'radial-gradient(circle,rgba(180,111,255,0.8),rgba(98,0,234,0.2))', border: '1px solid #d4a5ff', flexShrink: 0 }} />
              <span className="legend-label">HCHO Hotspot (true z-score)</span>
            </div>
            <div className="legend-row">
              <span style={{ color: '#00e5cc', fontWeight: 700, width: 14, textAlign: 'center' }}>↑</span>
              <span className="legend-label">10m Wind (points downwind)</span>
            </div>
            <hr className="legend-divider" />
            <div className="legend-title">FRP Color Scale</div>
            <div style={{ display: 'flex', gap: 6, fontSize: 10, fontFamily: 'var(--font-mono)', color: 'var(--text-secondary)' }}>
              <span style={{ color: '#ffea00' }}>●&lt;8</span>
              <span style={{ color: '#ff9100' }}>●8+</span>
              <span style={{ color: '#ff5200' }}>●20+</span>
              <span style={{ color: '#ff1744' }}>●50+ MW</span>
            </div>
          </div>

          <style>{`
            @keyframes fire-pulse {
              from { filter: brightness(0.95); }
              to   { filter: brightness(1.3); }
            }
            .leaflet-popup-content-wrapper, .leaflet-popup-tip { background: transparent !important; border: none !important; box-shadow: none !important; }
            .leaflet-popup-content { margin: 0 !important; }
          `}</style>
        </div>
      </div>

      {/* Controls bar */}
      <div className="controls-bar">
        <button
          id="play-pause-btn"
          className="play-btn"
          onClick={() => setPlaying(p => !p)}
          aria-label={playing ? 'Pause' : 'Play'}
          disabled={loading || dates.length < 2}
        >
          {playing ? '⏸' : '▶'}
        </button>

        <div className="speed-pills">
          {[
            { ms: 1800, lbl: '0.5×' },
            { ms: 1100, lbl: '1×' },
            { ms: 550,  lbl: '2×' },
          ].map(s => (
            <button
              key={s.ms}
              className={`speed-pill${speed === s.ms ? ' active' : ''}`}
              onClick={() => setSpeed(s.ms)}
            >
              {s.lbl}
            </button>
          ))}
        </div>

        <div className="slider-wrap">
          <div className="date-label">
            {currentDate ? formatDateDisplay(currentDate) : '—'}
            <span style={{ marginLeft: 12, fontSize: 10, color: 'var(--text-muted)' }}>
              Day {dates.length ? dateIdx + 1 : 0} of {dates.length} (Live 7-day window)
            </span>
          </div>
          <input
            type="range"
            className="date-slider"
            min={0}
            max={Math.max(dates.length - 1, 0)}
            value={Math.min(dateIdx, Math.max(dates.length - 1, 0))}
            onChange={e => {
              setPlaying(false);
              setDateIdx(Number(e.target.value));
            }}
          />
          <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: 2 }}>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>
              {dates[0] ? formatDateDisplay(dates[0]) : ''}
            </span>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>
              {dates[dates.length - 1] ? formatDateDisplay(dates[dates.length - 1]) : ''}
            </span>
          </div>
        </div>

        <div className="counters">
          <div className="counter-chip">
            <div className="counter-chip-val" style={{ color: '#ff5200' }}>{todayFires.length}</div>
            <div className="counter-chip-lbl">Fires</div>
          </div>
          <div className="counter-chip">
            <div className="counter-chip-val" style={{ color: '#ff9100' }}>{Math.round(todayFrp)}</div>
            <div className="counter-chip-lbl">FRP (MW)</div>
          </div>
          <div className="counter-chip">
            <div className="counter-chip-val" style={{ color: '#b46fff' }}>{todayHchoHotspots.length}</div>
            <div className="counter-chip-lbl">Hotspots</div>
          </div>
          <div className="counter-chip">
            <div className="counter-chip-val" style={{ color: 'var(--accent-cyan)' }}>{peakTodayHcho}</div>
            <div className="counter-chip-lbl">Peak HCHO</div>
          </div>
        </div>
      </div>

      {/* Quantitative Fire -> HCHO Lag Correlation & Source Attribution */}
      {data?.correlation && (
        <div className="corr-grid">
          <div className="spec-panel" style={{ marginTop: 0 }}>
            <div className="spec-title">Fire → HCHO Transport Lag Correlation (7-Day Daily Series)</div>
            <div className="lag-cards">
              {data.correlation.lags.map(l => {
                const isBest = data.correlation.strongestLag?.lagDays === l.lagDays;
                return (
                  <div className="lag-card" key={l.lagDays} style={{ borderColor: isBest ? 'rgba(0,229,204,0.5)' : 'var(--border)' }}>
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: isBest ? 'var(--accent-cyan)' : 'var(--text-muted)' }}>
                      {l.label} {isBest ? '★' : ''}
                    </div>
                    <div style={{ fontFamily: 'var(--font-main)', fontSize: 20, fontWeight: 700, marginTop: 4 }}>
                      r = {l.rFires ?? '—'}
                    </div>
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-secondary)' }}>
                      FRP r = {l.rFrp ?? '—'}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="spec-panel" style={{ marginTop: 0 }}>
            <div className="spec-title">HCHO Hotspot Source Attribution (0–2d Fire Proximity)</div>
            <div className="attr-list">
              {Object.entries(data.correlation.sourceAttribution || {}).map(([label, count]) => (
                <div className="attr-row" key={label}>
                  <span>{label}</span>
                  <strong>{count} cell-days</strong>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Real Sentinel-5P TROPOMI Z-score + DBSCAN Hotspot Clusters (Both Study Periods) */}
      {s5pDbscan?.periods && (
        <div className="spec-panel" style={{ margin: '0 28px 32px' }}>
          <div className="spec-title">
            Actual Sentinel-5P TROPOMI HCHO Hotspots (Z-Score + DBSCAN Clustering · Units: mol/m²)
          </div>
          <div className="model-compare-grid">
            {Object.entries(s5pDbscan.periods).map(([pk, pdata]) => (
              <div className="model-card" key={pk} style={{ borderColor: 'rgba(180,111,255,0.45)' }}>
                <div className="model-card-title" style={{ color: 'var(--accent-violet)' }}>{pdata.label}</div>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--text-secondary)', marginBottom: 8 }}>
                  Baseline: {pdata.baseline_mean_mol_m2} ± {pdata.baseline_std_mol_m2} mol/m² · Flagged cells (z ≥ {pdata.z_threshold}): <strong>{pdata.hotspot_cells}</strong>
                </div>
                {pdata.dbscan_clusters.map(cl => (
                  <div className="attr-row" key={cl.cluster_id} style={{ marginTop: 6 }}>
                    <div>
                      <strong>{cl.region_name}</strong>
                      <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                        Center {cl.center_lat}°N, {cl.center_lon}°E · {cl.cell_count} cells · Max {cl.max_zscore}σ
                      </div>
                    </div>
                    <div style={{ textAlign: 'right', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                      <div style={{ color: '#ff9100' }}>{cl.total_fires_100km.toLocaleString()} fires</div>
                      <div style={{ color: 'var(--accent-cyan)' }}>{cl.mean_wind_ms} m/s wind</div>
                    </div>
                  </div>
                ))}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
