import { useEffect, useRef } from 'react';
import { speedColor } from '../utils';

export default function WindPanel({ wind, bounds, scopeLabel, dataTime }) {
  const canvasRef = useRef(null);
  const animRef = useRef(null);

  const field = wind?.field || [];
  const hourly = wind?.hourly24h || [];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !field.length || !bounds) return;
    const ctx = canvas.getContext('2d');

    const { latMin, latMax, lonMin, lonMax } = bounds;

    function toCanvas(lat, lon) {
      const x = ((lon - lonMin) / (lonMax - lonMin)) * canvas.width;
      const y = ((latMax - lat) / (latMax - latMin)) * canvas.height;
      return { x, y };
    }

    // Inverse-distance weighting interpolation across the live Open-Meteo grid
    function getWindAt(lat, lon) {
      let wSum = 0;
      let uSum = 0;
      let vSum = 0;
      for (const f of field) {
        const d2 = (f.lat - lat) ** 2 + (f.lon - lon) ** 2;
        if (d2 < 1e-6) return { u: f.u, v: f.v, speed: f.speed_ms };
        const w = 1 / (d2 + 0.02);
        wSum += w;
        uSum += f.u * w;
        vSum += f.v * w;
      }
      const u = uSum / (wSum || 1);
      const v = vSum / (wSum || 1);
      return { u, v, speed: Math.sqrt(u * u + v * v) };
    }

    const NUM_PARTICLES = 320;
    const particles = Array.from({ length: NUM_PARTICLES }, () => ({
      lat: latMin + Math.random() * (latMax - latMin),
      lon: lonMin + Math.random() * (lonMax - lonMin),
      age: Math.floor(Math.random() * 70),
      maxAge: 55 + Math.floor(Math.random() * 55),
    }));

    // Scale step cleanly for both calm and windy days
    const maxSpd = Math.max(...field.map(f => f.speed_ms), 0.5);
    const dtScale = Math.min(Math.max(0.004 / maxSpd, 0.0005), 0.004);

    ctx.fillStyle = '#0b121e';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    function draw() {
      const W = canvas.width;
      const H = canvas.height;

      // Trail fade
      ctx.fillStyle = 'rgba(11,18,30,0.16)';
      ctx.fillRect(0, 0, W, H);

      // Animated streamlines
      for (const p of particles) {
        p.age++;
        if (p.age > p.maxAge) {
          p.lat = latMin + Math.random() * (latMax - latMin);
          p.lon = lonMin + Math.random() * (lonMax - lonMin);
          p.age = 0;
          continue;
        }
        const w = getWindAt(p.lat, p.lon);
        const prev = toCanvas(p.lat, p.lon);
        p.lon += w.u * dtScale;
        p.lat += w.v * dtScale;

        if (p.lat < latMin || p.lat > latMax || p.lon < lonMin || p.lon > lonMax) {
          p.lat = latMin + Math.random() * (latMax - latMin);
          p.lon = lonMin + Math.random() * (lonMax - lonMin);
          p.age = 0;
          continue;
        }

        const cur = toCanvas(p.lat, p.lon);
        const alpha = (1 - p.age / p.maxAge) * 0.78;
        ctx.beginPath();
        ctx.moveTo(prev.x, prev.y);
        ctx.lineTo(cur.x, cur.y);
        ctx.strokeStyle = speedColor(w.speed).replace('rgb', 'rgba').replace(')', `,${alpha})`);
        ctx.lineWidth = 1.2 + Math.min(w.speed * 0.14, 1.5);
        ctx.stroke();
      }

      // Real grid vector arrows
      for (const f of field) {
        const pos = toCanvas(f.lat, f.lon);
        const spd = Math.max(f.speed_ms, 0.05);
        const scale = Math.min(Math.max(spd * 5.2, 8), 22);
        const dx = (f.u / spd) * scale;
        const dy = -(f.v / spd) * scale;
        const color = speedColor(f.speed_ms);

        ctx.save();
        ctx.globalAlpha = 0.72;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(pos.x - dx * 0.45, pos.y - dy * 0.45);
        ctx.lineTo(pos.x + dx * 0.65, pos.y + dy * 0.65);
        ctx.stroke();

        const angle = Math.atan2(dy, dx);
        const hs = 5;
        ctx.beginPath();
        ctx.moveTo(pos.x + dx * 0.65, pos.y + dy * 0.65);
        ctx.lineTo(pos.x + dx * 0.65 - hs * Math.cos(angle - 0.55), pos.y + dy * 0.65 - hs * Math.sin(angle - 0.55));
        ctx.lineTo(pos.x + dx * 0.65 - hs * Math.cos(angle + 0.55), pos.y + dy * 0.65 - hs * Math.sin(angle + 0.55));
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      animRef.current = requestAnimationFrame(draw);
    }

    animRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animRef.current);
  }, [field, bounds]);

  const SPEED_STOPS = [0, 2, 4, 6, 8, 10];
  const needleRot = wind?.toDeg ?? 0; // arrow points in direction smoke is advected TO

  return (
    <div className="wind-panel">
      {/* Header */}
      <div className="wind-panel-header">
        <div>
          <div className="wind-panel-title">
            <span className="wind-icon">💨</span>
            Live 10m Wind Transport Field
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', marginTop: 2 }}>
            Open-Meteo live grid · {field.length} stations · {dataTime ? `Valid ${dataTime.replace('T', ' ')} IST` : 'Loading...'}
          </div>
        </div>

        <div className="wind-meta">
          <div className="wind-meta-chip">
            <span className="wind-meta-lbl">Mean Speed</span>
            <span className="wind-meta-val">
              {wind?.avgSpeedMs ?? '—'} <span style={{ fontSize: 10 }}>m/s</span>
            </span>
          </div>
          <div className="wind-meta-chip">
            <span className="wind-meta-lbl">Blowing From</span>
            <span className="wind-meta-val">{wind?.fromDirLabel ?? '—'}</span>
          </div>
          <div className="wind-meta-chip">
            <span className="wind-meta-lbl">Smoke Toward</span>
            <span className="wind-meta-val" style={{ color: '#ff9100' }}>
              {wind?.toDirLabel ?? '—'}
            </span>
          </div>
        </div>
      </div>

      {/* Canvas */}
      <div className="wind-canvas-wrap">
        <canvas
          ref={canvasRef}
          width={960}
          height={260}
          className="wind-canvas"
        />
        <div className="wind-overlay-label top-left">{(scopeLabel || 'PUNJAB').toUpperCase()} LIVE STREAMLINES</div>
        <div className="wind-overlay-label top-right">10m AGL · Real Vector Interpolation</div>

        {/* Speed legend */}
        <div className="wind-speed-legend">
          <div className="wind-legend-title">Wind Speed (m/s)</div>
          <div className="wind-legend-bar">
            {SPEED_STOPS.map(spd => (
              <div key={spd} className="wind-legend-seg">
                <div className="wind-legend-color" style={{ background: speedColor(spd) }} />
                <span className="wind-legend-lbl">{spd}{spd === 10 ? '+' : ''}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Real rotating compass rose showing advection direction */}
        <div className="wind-compass" title={`Advecting toward ${wind?.toDirLabel ?? ''} (${needleRot}°)`}>
          <div className="compass-ring">
            {['N', 'E', 'S', 'W'].map((d, i) => (
              <div
                key={d}
                className="compass-label"
                style={{ transform: `rotate(${i * 90}deg) translateY(-27px) rotate(-${i * 90}deg)` }}
              >
                {d}
              </div>
            ))}
            <div className="compass-needle" style={{ transform: `rotate(${needleRot}deg)`, transition: 'transform 0.6s ease' }}>
              <div className="needle-north" />
              <div className="needle-south" />
            </div>
            <div className="compass-center" />
          </div>
        </div>
      </div>

      {/* Real Hourly Wind Strip */}
      <div className="wind-hourly-strip">
        <div className="wind-hourly-title">Live Hourly Wind · Last 24h (m/s · arrow points downwind)</div>
        <div className="wind-hourly-cells">
          {hourly.map((h, i) => (
            <div
              key={`${h.time}-${i}`}
              className="wind-hour-cell"
              title={`${h.time}: ${h.speed_ms} m/s from ${h.dir_label} (${h.from_deg}°)`}
            >
              <div className="wind-hour-label">{h.label}</div>
              <div
                className="wind-hour-arrow"
                style={{
                  transform: `rotate(${h.to_deg}deg)`,
                  color: speedColor(h.speed_ms),
                }}
              >
                ↑
              </div>
              <div className="wind-hour-spd" style={{ color: speedColor(h.speed_ms) }}>
                {h.speed_ms}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
