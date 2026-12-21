// Official Indian CPCB National Air Quality Index (NAQI) calculation
// All breakpoints match CPCB guidelines for 24-hr (8-hr for CO/O3) standards.
// Units expected:
//   pm2_5: µg/m³ | pm10: µg/m³ | no2: µg/m³ | so2: µg/m³ | o3: µg/m³ | co: mg/m³

const BREAKPOINTS = {
  pm2_5: [
    [0, 30, 0, 50],
    [30, 60, 51, 100],
    [60, 90, 101, 200],
    [90, 120, 201, 300],
    [120, 250, 301, 400],
    [250, 380, 401, 500],
  ],
  pm10: [
    [0, 50, 0, 50],
    [50, 100, 51, 100],
    [100, 250, 101, 200],
    [250, 350, 201, 300],
    [350, 430, 301, 400],
    [430, 510, 401, 500],
  ],
  no2: [
    [0, 40, 0, 50],
    [40, 80, 51, 100],
    [80, 180, 101, 200],
    [180, 280, 201, 300],
    [280, 400, 301, 400],
    [400, 520, 401, 500],
  ],
  so2: [
    [0, 40, 0, 50],
    [40, 80, 51, 100],
    [80, 380, 101, 200],
    [380, 800, 201, 300],
    [800, 1600, 301, 400],
    [1600, 2400, 401, 500],
  ],
  co: [
    [0, 1.0, 0, 50],
    [1.0, 2.0, 51, 100],
    [2.0, 10, 101, 200],
    [10, 17, 201, 300],
    [17, 34, 301, 400],
    [34, 51, 401, 500],
  ],
  o3: [
    [0, 50, 0, 50],
    [50, 100, 51, 100],
    [100, 168, 101, 200],
    [168, 208, 201, 300],
    [208, 748, 301, 400],
    [748, 1000, 401, 500],
  ],
  nh3: [
    [0, 200, 0, 50],
    [200, 400, 51, 100],
    [400, 800, 101, 200],
    [800, 1200, 201, 300],
    [1200, 1800, 301, 400],
    [1800, 2400, 401, 500],
  ],
};

const POLLUTANT_LABELS = {
  pm2_5: 'PM2.5',
  pm10: 'PM10',
  no2: 'NO₂',
  so2: 'SO₂',
  co: 'CO',
  o3: 'O₃',
  nh3: 'NH₃',
};

export function subIndex(pollutant, value) {
  if (value === null || value === undefined || !Number.isFinite(value) || value < 0) return null;
  const bps = BREAKPOINTS[pollutant];
  if (!bps) return null;
  for (const [cLo, cHi, iLo, iHi] of bps) {
    if (value >= cLo && value <= cHi) {
      return Math.round(((iHi - iLo) / (cHi - cLo)) * (value - cLo) + iLo);
    }
  }
  const last = bps[bps.length - 1];
  if (value > last[1]) return 500;
  return 0;
}

export function getAqiCategory(aqi) {
  if (aqi <= 50) return { label: 'Good', color: '#00c853' };
  if (aqi <= 100) return { label: 'Satisfactory', color: '#aeea00' };
  if (aqi <= 200) return { label: 'Moderate', color: '#ffd600' };
  if (aqi <= 300) return { label: 'Poor', color: '#ff6d00' };
  if (aqi <= 400) return { label: 'Very Poor', color: '#dd2c00' };
  return { label: 'Severe', color: '#8e0000' };
}

/**
 * Compute Indian CPCB National AQI from pollutant concentrations.
 * Open-Meteo CO arrives in µg/m³ so caller should pass co_mg_m3 = co / 1000.
 */
export function computeCpcbAqi({ pm2_5, pm10, no2, so2, co_mg_m3, o3, nh3 = null }) {
  const subs = {
    pm2_5: subIndex('pm2_5', pm2_5),
    pm10: subIndex('pm10', pm10),
    no2: subIndex('no2', no2),
    so2: subIndex('so2', so2),
    co: subIndex('co', co_mg_m3),
    o3: subIndex('o3', o3),
    nh3: subIndex('nh3', nh3),
  };

  let maxAqi = 0;
  let dominantKey = 'pm2_5';
  let validCount = 0;
  for (const [key, val] of Object.entries(subs)) {
    if (val === null) continue;
    validCount++;
    if (val >= maxAqi) {
      maxAqi = val;
      dominantKey = key;
    }
  }

  return {
    aqi: maxAqi,
    dominantKey,
    dominantPollutant: POLLUTANT_LABELS[dominantKey] || dominantKey.toUpperCase(),
    subIndices: subs,
    validPollutants: validCount,
    category: getAqiCategory(maxAqi).label,
    color: getAqiCategory(maxAqi).color,
  };
}

/**
 * Convert meteorological wind speed + direction (degrees FROM which wind blows)
 * into eastward (u) and northward (v) advection velocity components (m/s).
 */
export function windToUV(speedKmh, dirFromDeg) {
  const speedMs = (Number(speedKmh) || 0) / 3.6;
  const rad = ((Number(dirFromDeg) || 0) * Math.PI) / 180;
  // Wind blowing FROM dirFromDeg moves TOWARD dirFromDeg + 180
  const u = -speedMs * Math.sin(rad);
  const v = -speedMs * Math.cos(rad);
  const toDeg = ((Number(dirFromDeg) || 0) + 180) % 360;
  return { speedMs, u, v, fromDeg: (Number(dirFromDeg) || 0) % 360, toDeg };
}

export function windDirLabel(deg) {
  const dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 22.5) % 16];
}
