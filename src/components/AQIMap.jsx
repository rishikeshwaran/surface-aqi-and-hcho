import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet.heat';
import { getAqiCategory, AQI_SCALE, formatDateTimeIST } from '../utils';
import AQIInfoPanel from './AQIInfoPanel';
import WindPanel from './WindPanel';

const LAYERS = [
  { id: 'cpcb_aqi', label: 'CPCB AQI', unit: '', max: 500, fmt: v => Math.round(v) },
  { id: 'pm2_5',    label: 'PM₂.₅',    unit: ' µg/m³', max: 250, fmt: v => Number(v).toFixed(1) },
  { id: 'aod',      label: 'AOD',      unit: '', max: 1.5, fmt: v => Number(v).toFixed(2) },
  { id: 'hcho',     label: 'HCHO',     unit: ' µg/m³', max: 20, fmt: v => Number(v).toFixed(1) },
  { id: 'pblh_m',   label: 'PBLH',     unit: ' m', max: 1800, fmt: v => Math.round(v) },
];

const GRADIENTS = {
  cpcb_aqi: { 0.0: '#00c853', 0.2: '#aeea00', 0.4: '#ffd600', 0.6: '#ff6d00', 0.8: '#dd2c00', 1.0: '#8e0000' },
  pm2_5:    { 0.0: '#00c853', 0.24: '#aeea00', 0.36: '#ffd600', 0.5: '#ff6d00', 0.75: '#dd2c00', 1.0: '#8e0000' },
  aod:      { 0.0: '#0d47a1', 0.25: '#00e5cc', 0.5: '#ffd600', 0.75: '#ff6d00', 1.0: '#dd2c00' },
  hcho:     { 0.0: '#1a237e', 0.3: '#7c4dff', 0.6: '#b46fff', 0.85: '#ff4081', 1.0: '#ff1744' },
  pblh_m:   { 0.0: '#dd2c00', 0.25: '#ff6d00', 0.5: '#ffd600', 0.75: '#00e5cc', 1.0: '#3b9eff' },
};

const SCOPE_VIEW = {
  punjab:       { name: 'Punjab',     center: [31.1, 75.3],  zoom: 7 },
  'nw-india':   { name: 'NW India',   center: [30.3, 75.8],  zoom: 6 },
  'tamil-nadu': { name: 'Tamil Nadu', center: [10.95, 78.4], zoom: 7 },
  'all-india':  { name: 'All India',  center: [21.5, 79.0],  zoom: 5 },
};

export default function AQIMap({ api, scope, fireStats, groundData }) {
  const { data, loading, error, refetch } = api;
  const grid = data?.grid || [];
  const stats = data?.stats;
  const bounds = data?.bounds;
  const gibsLayers = data?.gibsLayers || [];
  const groundStations = groundData?.stations || [];

  const mapRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const heatLayerRef = useRef(null);
  const gibsLayerRef = useRef(null);
  const markersRef = useRef([]);
  const groundMarkersRef = useRef([]);

  const [showMarkers, setShowMarkers] = useState(true);
  const [showGround, setShowGround] = useState(true);
  const [activeLayer, setActiveLayer] = useState('cpcb_aqi');
  const [activeGibs, setActiveGibs] = useState('none');
  const [selectedCell, setSelectedCell] = useState(null);
  const [dataMode, setDataMode] = useState('live_cams');
  const [studyJson, setStudyJson] = useState(null);

  useEffect(() => {
    fetch('/data/india_study_predictions.json')
      .then(r => (r.ok ? r.json() : null))
      .then(d => { if (d) setStudyJson(d); })
      .catch(() => {});
  }, []);

  const activeStudy = dataMode !== 'live_cams' ? studyJson?.periods?.[dataMode] : null;
  const displayGrid = activeStudy
    ? activeStudy.cells.map(c => ({
        lat: c.lat,
        lon: c.lon,
        cpcb_aqi: c.cpcb_aqi ?? 0,
        category: c.category,
        dominant_pollutant: c.dominant,
        pm2_5: c.pm25,
        pm10: c.pm10,
        no2: c.no2,
        so2: c.so2,
        co_mg_m3: c.co,
        o3: c.o3,
        aod: c.modis_aod ?? 'n/a',
        pblh_m: c.pblh_m ?? '—',
        hcho: c.s5p_hcho ?? '—',
        wind_speed_ms: '—',
        wind_dir_label: '',
        confidence: 'high',
      }))
    : grid;

  const layerCfg = LAYERS.find(l => l.id === activeLayer) || LAYERS[0];

  // Init Leaflet map once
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
    mapInstanceRef.current = map;

    const fix = () => map.invalidateSize();
    setTimeout(fix, 60);
    setTimeout(fix, 250);
    const ro = new ResizeObserver(() => map.invalidateSize());
    ro.observe(mapRef.current);

    return () => {
      ro.disconnect();
      map.remove();
      mapInstanceRef.current = null;
      heatLayerRef.current = null;
      gibsLayerRef.current = null;
      markersRef.current = [];
      groundMarkersRef.current = [];
    };
  }, [scope]);

  // Fit bounds when live data arrives
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !bounds) return;
    const leafletBounds = L.latLngBounds(
      [bounds.latMin - 0.15, bounds.lonMin - 0.15],
      [bounds.latMax + 0.15, bounds.lonMax + 0.15]
    );
    map.fitBounds(leafletBounds, { padding: [22, 22] });
  }, [bounds]);

  // Render live heatmap + interactive grid cell markers
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map || !displayGrid.length) return;

    if (heatLayerRef.current) map.removeLayer(heatLayerRef.current);
    markersRef.current.forEach(m => m.remove());
    markersRef.current = [];

    const vals = displayGrid.map(r => Number(r[activeLayer]) || 0);
    const dynamicMax = Math.max(layerCfg.max * 0.4, ...vals);

    const heatPoints = displayGrid.map(row => {
      const val = Number(row[activeLayer]) || 0;
      const intensity = activeLayer === 'cpcb_aqi'
        ? Math.min(val / 500, 1)
        : Math.min(val / Math.max(dynamicMax, 0.01), 1);
      return [row.lat, row.lon, Math.max(intensity, 0.08)];
    });

    const heat = L.heatLayer(heatPoints, {
      radius: activeStudy || scope === 'nw-india' || scope === 'all-india' ? 38 : 46,
      blur: 28,
      maxZoom: 10,
      max: 1,
      gradient: GRADIENTS[activeLayer],
    });
    heat.addTo(map);
    heatLayerRef.current = heat;

    displayGrid.forEach(row => {
      const cat = getAqiCategory(row.cpcb_aqi);
      const isMed = row.confidence === 'medium';
      const isSelected = selectedCell && selectedCell.lat === row.lat && selectedCell.lon === row.lon;
      const dotColor = activeLayer === 'cpcb_aqi'
        ? cat.color
        : activeLayer === 'hcho'
        ? '#b46fff'
        : activeLayer === 'pblh_m'
        ? '#00e5cc'
        : '#3b9eff';

      const size = isSelected ? 22 : 14;
      const svg = `<svg width="${size}" height="${size}" xmlns="http://www.w3.org/2000/svg">
        <circle cx="${size / 2}" cy="${size / 2}" r="${size / 2 - 2}"
          fill="${dotColor}"
          fill-opacity="${isSelected ? 0.95 : isMed ? 0.35 : 0.68}"
          stroke="${isSelected ? '#ffffff' : dotColor}"
          stroke-width="${isSelected ? 2.2 : 1.2}"
          stroke-dasharray="${isMed && !isSelected ? '2,2' : 'none'}"
        />
      </svg>`;

      const icon = L.divIcon({ html: svg, className: '', iconSize: [size, size], iconAnchor: [size / 2, size / 2] });
      const marker = L.marker([row.lat, row.lon], { icon, opacity: showMarkers ? 1 : 0 });

      marker.on('click', () => setSelectedCell(row));
      marker.bindTooltip(
        `<div class="custom-tooltip">
          <div class="tooltip-aqi" style="color:${cat.color}">${row.cpcb_aqi}</div>
          <div class="tooltip-cat">${cat.label} · Dom: ${row.dominant_pollutant}</div>
          <div class="tooltip-row"><span class="tooltip-key">PM₂.₅</span><span class="tooltip-val">${row.pm2_5} µg/m³</span></div>
          <div class="tooltip-row"><span class="tooltip-key">PM₁₀</span><span class="tooltip-val">${row.pm10} µg/m³</span></div>
          <div class="tooltip-row"><span class="tooltip-key">AOD</span><span class="tooltip-val">${row.aod}</span></div>
          <div class="tooltip-row"><span class="tooltip-key">PBLH</span><span class="tooltip-val">${row.pblh_m} m</span></div>
          <div class="tooltip-row"><span class="tooltip-key">HCHO</span><span class="tooltip-val">${row.hcho} µg/m³</span></div>
          <div class="tooltip-row"><span class="tooltip-key">WIND</span><span class="tooltip-val">${row.wind_speed_ms} m/s ${row.wind_dir_label}</span></div>
          <div class="tooltip-row"><span class="tooltip-key">CONF</span><span class="tooltip-val">${row.confidence.toUpperCase()}</span></div>
        </div>`,
        { direction: 'top', offset: [0, -8], className: 'leaflet-tooltip-clean' }
      );
      marker.addTo(map);
      markersRef.current.push(marker);
    });
  }, [displayGrid, activeLayer, scope, selectedCell, activeStudy]);

  useEffect(() => {
    markersRef.current.forEach(m => m.setOpacity(showMarkers ? 1 : 0));
  }, [showMarkers]);

  // Toggle NASA GIBS satellite raster overlay (MODIS AOD / OMI SO2)
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;
    if (gibsLayerRef.current) {
      map.removeLayer(gibsLayerRef.current);
      gibsLayerRef.current = null;
    }
    if (activeGibs === 'none') return;
    const cfg = gibsLayers.find(g => g.id === activeGibs);
    if (!cfg) return;
    const layer = L.tileLayer(cfg.url, {
      maxNativeZoom: cfg.maxNativeZoom || 6,
      maxZoom: 16,
      opacity: 0.62,
      attribution: cfg.attribution,
    });
    layer.addTo(map);
    gibsLayerRef.current = layer;
  }, [activeGibs, gibsLayers]);

  // Render physical CPCB / OpenAQ / WAQI ground-truth stations
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;
    groundMarkersRef.current.forEach(m => m.remove());
    groundMarkersRef.current = [];
    if (!showGround || !groundStations.length) return;

    groundStations.forEach(st => {
      const cat = getAqiCategory(st.cpcb_aqi);
      const svg = `<svg width="18" height="18" xmlns="http://www.w3.org/2000/svg">
        <rect x="3" y="3" width="12" height="12" transform="rotate(45 9 9)"
          fill="${cat.color}" stroke="#ffffff" stroke-width="2" />
      </svg>`;
      const icon = L.divIcon({ html: svg, className: '', iconSize: [18, 18], iconAnchor: [9, 9] });
      const marker = L.marker([st.lat, st.lon], { icon, zIndexOffset: 500 });
      marker.bindTooltip(
        `<div class="custom-tooltip">
          <div class="tooltip-aqi" style="color:${cat.color}">${st.cpcb_aqi} <span style="font-size:11px;color:#00e5cc">GROUND</span></div>
          <div class="tooltip-cat">${st.station}</div>
          <div class="tooltip-row"><span class="tooltip-key">SRC</span><span class="tooltip-val">${st.source}</span></div>
          ${st.pm2_5 !== null ? `<div class="tooltip-row"><span class="tooltip-key">OBS PM₂.₅</span><span class="tooltip-val">${st.pm2_5} µg/m³</span></div>` : ''}
          <div class="tooltip-row"><span class="tooltip-key">GRID AQI</span><span class="tooltip-val">${st.matched_cell?.cpcb_aqi ?? '—'} (${st.distance_km} km)</span></div>
          ${st.aqi_residual !== null ? `<div class="tooltip-row"><span class="tooltip-key">RESIDUAL</span><span class="tooltip-val">${st.aqi_residual >= 0 ? '+' : ''}${st.aqi_residual}</span></div>` : ''}
        </div>`,
        { direction: 'top', offset: [0, -8], className: 'leaflet-tooltip-clean' }
      );
      marker.addTo(map);
      groundMarkersRef.current.push(marker);
    });
  }, [groundStations, showGround]);

  const statAvgCat = getAqiCategory(stats?.avgAqi ?? 0);

  return (
    <div>
      {/* Hero */}
      <div className="hero">
        <div className="hero-eyebrow">▸ View 01 — Real-Time Surface AQI &amp; Atmospheric Physics</div>
        <h1 className="hero-title">
          {(SCOPE_VIEW[scope] || SCOPE_VIEW.punjab).name} Live Air Quality <span>Intelligence Map</span>
        </h1>
        <p className="hero-statement">
          {activeStudy ? (
            <>
              Showing <strong>trained SkyAQI ML predictions</strong> ({activeStudy.label}, {activeStudy.cell_count} India land cells)
              using <strong>Sentinel-5P TROPOMI (GEE)</strong>, <strong>ERA5 (CDS)</strong>, and <strong>NASA FIRMS</strong>. Mean CPCB AQI: <strong>{activeStudy.mean_aqi}</strong>.
            </>
          ) : (
            <>
              Live view displays <strong>Open-Meteo CAMS model data</strong> (labeled as model data, not physical CPCB sensors) paired with
              live <strong>boundary layer height (PBLH)</strong> and 10m wind vectors. Switch to <strong>Study ML</strong> below to view saved India land-grid predictions.
            </>
          )}
        </p>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', marginBottom: 12 }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>SOURCE MODE:</span>
          {[
            { id: 'live_cams', label: 'Live CAMS (Model Data)' },
            { id: 'crop_burning_2025', label: 'Study ML: Crop Burning (Oct–Nov 2025)' },
            { id: 'forest_fires_2026', label: 'Study ML: Forest Fires (Mar–May 2026)' },
          ].map(m => (
            <button
              key={m.id}
              className={`layer-pill${dataMode === m.id ? ' active' : ''}`}
              onClick={() => { setSelectedCell(null); setDataMode(m.id); }}
            >
              {m.label}
            </button>
          ))}
        </div>
        {data?.dataTimeAq && (
          <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
            <div className="live-meta-line">
              <span className="live-dot-mini" />
              Valid: <strong>{formatDateTimeIST(data.dataTimeAq)}</strong> IST
              {data.cacheHit && <span className="cache-pill">Cached · {data.cacheAgeSec}s ago</span>}
            </div>
            <a className="export-link" href={`/api/export?scope=${scope}&format=csv`} download>
              ⬇ Export CSV
            </a>
            <a className="export-link" href={`/api/export?scope=${scope}&format=geojson`} download>
              ⬇ Export GeoJSON
            </a>
          </div>
        )}
      </div>

      {/* Error Banner */}
      {error && (
        <div className="error-banner">
          <span>⚠ Live API error: {error}</span>
          <button onClick={() => refetch(true)}>Retry now</button>
        </div>
      )}

      {/* Stat cards */}
      <div className="stat-cards section-gap">
        <div className="stat-card">
          <div className="stat-card-label">Mean CPCB AQI</div>
          <div className="stat-card-value" style={{ color: statAvgCat.color }}>
            {loading && !stats ? '—' : stats?.avgAqi}
          </div>
          <div className="stat-card-sub">
            {stats ? `${statAvgCat.label} · Dom: ${stats.dominantPollutant}` : 'Loading...'}
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-card-label">Peak Cell AQI</div>
          <div className="stat-card-value" style={{ color: getAqiCategory(stats?.maxAqi ?? 0).color }}>
            {loading && !stats ? '—' : stats?.maxAqi}
          </div>
          <div className="stat-card-sub">
            {stats ? `Range ${stats.minAqi}–${stats.maxAqi}` : ''}
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-card-label">Area in Poor+</div>
          <div className="stat-card-value" style={{ color: '#ff6d00' }}>
            {loading && !stats ? '—' : `${stats?.pctPoorPlus}%`}
          </div>
          <div className="stat-card-sub">Cells with AQI &gt; 200</div>
        </div>

        <div className="stat-card">
          <div className="stat-card-label">Mean PBLH (Real)</div>
          <div className="stat-card-value" style={{ color: 'var(--accent-cyan)' }}>
            {loading && !stats ? '—' : `${stats?.meanPblh}m`}
          </div>
          <div className="stat-card-sub">
            {stats ? `AOD ${stats.meanAod} · Cloud ${stats.meanCloud ?? 0}%` : 'Mixing height'}
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-card-label">Mean HCHO</div>
          <div className="stat-card-value" style={{ color: 'var(--accent-violet)' }}>
            {loading && !stats ? '—' : stats?.meanHcho}
          </div>
          <div className="stat-card-sub">µg/m³ · CAMS live</div>
        </div>

        <div className="stat-card">
          <div className="stat-card-label">Active Fires (7d)</div>
          <div className="stat-card-value" style={{ color: '#ff5200' }}>
            {fireStats ? fireStats.totalFires : '—'}
          </div>
          <div className="stat-card-sub">
            {fireStats ? `Total FRP: ${fireStats.totalFrp} MW` : 'NASA FIRMS live'}
          </div>
        </div>
      </div>

      {/* Main layout: Map + AQI Panel */}
      <div className="aqi-main-layout section-gap">
        <div className="map-section-inner">
          <div className="map-container">
            <div className="map-inner" ref={mapRef} />

            {loading && !grid.length && (
              <div className="map-loading-overlay">
                <span className="map-loading-text">FETCHING LIVE CAMS + WEATHER GRID...</span>
              </div>
            )}

            {/* Layer selector + grid toggle + NASA GIBS satellite raster */}
            <div className="map-toggle-bar" style={{ flexWrap: 'wrap', maxWidth: '92%' }}>
              <div className="layer-pills">
                {LAYERS.map(l => (
                  <button
                    key={l.id}
                    className={`layer-pill${activeLayer === l.id ? ' active' : ''}`}
                    onClick={() => setActiveLayer(l.id)}
                  >
                    {l.label}
                  </button>
                ))}
              </div>
              <select
                className="gibs-select"
                value={activeGibs}
                onChange={e => setActiveGibs(e.target.value)}
                title="Overlay real NASA GIBS satellite raster tiles"
              >
                <option value="none">🛰 Satellite Raster: Off</option>
                {gibsLayers.map(g => (
                  <option key={g.id} value={g.id}>🛰 {g.label} ({g.date})</option>
                ))}
              </select>
              <label className="toggle-label">
                <input
                  type="checkbox"
                  checked={showMarkers}
                  onChange={e => setShowMarkers(e.target.checked)}
                  style={{ accentColor: 'var(--accent-cyan)' }}
                />
                <span>Grid ({grid.length})</span>
              </label>
              {groundStations.length > 0 && (
                <label className="toggle-label">
                  <input
                    type="checkbox"
                    checked={showGround}
                    onChange={e => setShowGround(e.target.checked)}
                    style={{ accentColor: '#ffd600' }}
                  />
                  <span>CPCB ({groundStations.length})</span>
                </label>
              )}
            </div>

            {/* Legend */}
            <div className="legend-panel">
              <div className="legend-title">
                {activeLayer === 'cpcb_aqi' ? 'CPCB AQI Scale' : `${layerCfg.label} Overlay`}
              </div>
              {activeLayer === 'cpcb_aqi' ? (
                AQI_SCALE.map(s => (
                  <div className="legend-row" key={s.label}>
                    <div className="legend-swatch" style={{ background: s.color }} />
                    <span className="legend-label">{s.label}</span>
                    <span className="legend-range">{s.min}–{s.max}</span>
                  </div>
                ))
              ) : (
                <div style={{ fontSize: 11, color: 'var(--text-secondary)', marginBottom: 6 }}>
                  <div
                    className="linear-legend-bar"
                    style={{
                      background:
                        activeLayer === 'hcho'
                          ? 'linear-gradient(90deg,#1a237e,#7c4dff,#b46fff,#ff4081,#ff1744)'
                          : activeLayer === 'pblh_m'
                          ? 'linear-gradient(90deg,#dd2c00,#ff6d00,#ffd600,#00e5cc,#3b9eff)'
                          : 'linear-gradient(90deg,#00c853,#ffd600,#ff6d00,#dd2c00)',
                    }}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 10 }}>
                    <span>Low</span>
                    <span>High{layerCfg.unit}</span>
                  </div>
                </div>
              )}

              <hr className="legend-divider" />
              <div className="legend-title">Confidence ({stats?.highConfCount ?? 0} high / {stats?.medConfCount ?? 0} med)</div>
              <div className="legend-conf-row">
                <div className="conf-high" />
                <span className="legend-label" style={{ fontSize: 11 }}>High — well-mixed</span>
              </div>
              <div className="legend-conf-row">
                <div className="conf-med" />
                <span className="legend-label" style={{ fontSize: 11, color: 'var(--text-muted)' }}>Med — PBLH &lt;120m / extreme</span>
              </div>
            </div>
          </div>
        </div>

        {/* Side panel */}
        <div className="aqi-panel-slot">
          <AQIInfoPanel
            avgAqi={stats?.avgAqi}
            dominantPollutant={stats?.dominantPollutant}
            pollutants={data?.regionPollutants}
            trend24h={data?.trend24h}
            selectedCell={selectedCell}
            onClearCell={() => setSelectedCell(null)}
            scopeLabel={data?.scopeLabel}
          />
        </div>
      </div>

      {/* Live Wind Panel */}
      <div style={{ padding: '0 28px 36px' }}>
        <WindPanel
          wind={data?.wind}
          bounds={bounds}
          scopeLabel={data?.scopeLabel}
          dataTime={data?.dataTimeWx}
        />
      </div>
    </div>
  );
}
