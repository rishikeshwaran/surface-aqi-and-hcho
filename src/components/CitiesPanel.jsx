import { useState, useMemo } from 'react';
import { formatDateTimeIST, getAqiCategory } from '../utils';

export default function CitiesPanel({ api }) {
  const { data, loading, error, refetch } = api;
  const cities = data?.cities || [];
  const [sortBy, setSortBy] = useState('cpcb_aqi');

  const sorted = useMemo(() => {
    return [...cities].sort((a, b) => (Number(b[sortBy]) || 0) - (Number(a[sortBy]) || 0));
  }, [cities, sortBy]);

  const chennai = cities.find(c => c.name === 'Chennai');
  const delhi = cities.find(c => c.name === 'Delhi');

  return (
    <div className="method-page animate-in">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 16, marginBottom: 24 }}>
        <div>
          <div className="hero-eyebrow">▸ Live Multi-City Benchmark Across India</div>
          <h1 className="method-title">Indian Cities — Live Surface AQI &amp; Satellite Comparison</h1>
          <p className="method-sub" style={{ marginBottom: 0 }}>
            Real-time CPCB NAQI, CAMS AOD, PBLH, HCHO, weather, and 7-day NASA FIRMS fire proximity (150 km radius) across 13 major Indian cities.
            {data?.dataTimeAq && (
              <span style={{ marginLeft: 10, color: 'var(--accent-cyan)', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                Valid: {formatDateTimeIST(data.dataTimeAq)} IST
              </span>
            )}
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>SORT BY:</span>
          {[
            { id: 'cpcb_aqi', label: 'CPCB AQI' },
            { id: 'pm2_5', label: 'PM₂.₅' },
            { id: 'hcho', label: 'HCHO' },
            { id: 'nearby_fires_150km', label: 'Fires (150km)' },
          ].map(s => (
            <button
              key={s.id}
              className={`layer-pill${sortBy === s.id ? ' active' : ''}`}
              onClick={() => setSortBy(s.id)}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="error-banner" style={{ margin: '0 0 20px' }}>
          <span>⚠ Live cities error: {error}</span>
          <button onClick={() => refetch(true)}>Retry</button>
        </div>
      )}

      {/* Chennai vs Delhi Spotlight (directly from ISRO PS3 Problem Statement) */}
      {chennai && delhi && (
        <div className="cities-spotlight">
          {[chennai, delhi].map(c => {
            const cat = getAqiCategory(c.cpcb_aqi);
            return (
              <div className="city-spot-card" key={c.name} style={{ borderColor: `${cat.color}55` }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div>
                    <div className="hero-eyebrow" style={{ marginBottom: 4 }}>{c.state}</div>
                    <div style={{ fontFamily: 'var(--font-main)', fontSize: 22, fontWeight: 700 }}>{c.name}</div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontFamily: 'var(--font-main)', fontSize: 36, fontWeight: 800, color: cat.color, lineHeight: 1 }}>
                      {c.cpcb_aqi}
                    </div>
                    <div style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: cat.color }}>{cat.label} · Dom: {c.dominant_pollutant}</div>
                  </div>
                </div>
                <div className="city-spot-grid">
                  <div><span>PM₂.₅ / PM₁₀</span><strong>{c.pm2_5} / {c.pm10}</strong></div>
                  <div><span>AOD / PBLH</span><strong>{c.aod} / {c.pblh_m}m</strong></div>
                  <div><span>HCHO</span><strong>{c.hcho} µg/m³</strong></div>
                  <div><span>Wind</span><strong>{c.wind_speed_ms} m/s {c.wind_dir_label}</strong></div>
                  <div><span>Temp / RH</span><strong>{c.temp_c}°C / {c.rh_pct}%</strong></div>
                  <div><span>Fires (150km)</span><strong style={{ color: c.nearby_fires_150km > 0 ? '#ff6d00' : 'var(--accent-cyan)' }}>{c.nearby_fires_150km} ({c.nearby_frp_mw} MW)</strong></div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Full Cities Table */}
      <div className="spec-panel" style={{ marginTop: 24, overflowX: 'auto' }}>
        <div className="spec-title">All 13 Monitored Indian Cities (Live CAMS + Weather + FIRMS)</div>
        {loading && !cities.length ? (
          <div style={{ padding: 24, fontFamily: 'var(--font-mono)', color: 'var(--accent-cyan)' }}>LOADING LIVE INDIAN CITIES...</div>
        ) : (
          <table className="cities-table">
            <thead>
              <tr>
                <th>City</th>
                <th>CPCB AQI</th>
                <th>Dom</th>
                <th>PM₂.₅</th>
                <th>PM₁₀</th>
                <th>AOD</th>
                <th>PBLH</th>
                <th>HCHO</th>
                <th>Wind</th>
                <th>Precip / Cloud</th>
                <th>Fires (150km)</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map(c => {
                const cat = getAqiCategory(c.cpcb_aqi);
                return (
                  <tr key={c.name}>
                    <td>
                      <strong>{c.name}</strong>
                      <div className="city-sub">{c.state}</div>
                    </td>
                    <td>
                      <span className="aqi-pill" style={{ background: `${cat.color}22`, color: cat.color, border: `1px solid ${cat.color}66` }}>
                        {c.cpcb_aqi} · {cat.label}
                      </span>
                    </td>
                    <td className="mono-muted">{c.dominant_pollutant}</td>
                    <td className="mono-muted">{c.pm2_5}</td>
                    <td className="mono-muted">{c.pm10}</td>
                    <td className="mono-muted">{c.aod}</td>
                    <td className="mono-muted">{c.pblh_m}m</td>
                    <td className="mono-muted" style={{ color: 'var(--accent-violet)' }}>{c.hcho}</td>
                    <td className="mono-muted">{c.wind_speed_ms} m/s {c.wind_dir_label}</td>
                    <td className="mono-muted">{c.precipitation_mm}mm · {c.cloud_cover_pct}%</td>
                    <td className="mono-muted" style={{ color: c.nearby_fires_150km > 0 ? '#ff6d00' : 'var(--text-muted)' }}>
                      {c.nearby_fires_150km}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
