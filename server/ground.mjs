import fs from 'node:fs';
import path from 'node:path';
import { computeCpcbAqi } from './aqi.mjs';

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos((lat1 * Math.PI) / 180) *
      Math.cos((lat2 * Math.PI) / 180) *
      Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

function round(v, d = 1) {
  if (!Number.isFinite(v)) return null;
  const f = 10 ** d;
  return Math.round(v * f) / f;
}

export function parseCpcbCsvText(text, sourceName = 'Uploaded CPCB CSV') {
  const lines = text.trim().split(/\r?\n/).filter(Boolean);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map(h => h.trim().toLowerCase());
  const col = (...names) => {
    for (const n of names) {
      const idx = headers.indexOf(n);
      if (idx !== -1) return idx;
    }
    return -1;
  };

  const iStation = col('station', 'station_name', 'city', 'location');
  const iLat = col('lat', 'latitude');
  const iLon = col('lon', 'lng', 'longitude');
  const iDate = col('date', 'timestamp', 'last_update');
  const iPm25 = col('pm25', 'pm2_5', 'pm2.5');
  const iPm10 = col('pm10');
  const iNo2 = col('no2');
  const iSo2 = col('so2');
  const iCo = col('co', 'co_mg_m3');
  const iO3 = col('o3', 'ozone');
  const iNh3 = col('nh3');
  const iPb = col('pb', 'lead');

  if (iLat === -1 || iLon === -1) return [];

  const stations = [];
  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(',').map(s => s.trim());
    const lat = Number(parts[iLat]);
    const lon = Number(parts[iLon]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;

    const num = idx => (idx !== -1 && parts[idx] !== '' && parts[idx] !== undefined ? Number(parts[idx]) : null);
    const pm25 = num(iPm25);
    const pm10 = num(iPm10);
    const no2 = num(iNo2);
    const so2 = num(iSo2);
    const co = num(iCo);
    const o3 = num(iO3);
    const nh3 = num(iNh3);
    const pb = num(iPb);

    const cpcb = computeCpcbAqi({ pm2_5: pm25, pm10, no2, so2, co_mg_m3: co, o3, nh3 });
    stations.push({
      station: iStation !== -1 ? parts[iStation] : `Station-${i}`,
      lat: round(lat, 4),
      lon: round(lon, 4),
      date: iDate !== -1 ? parts[iDate] : new Date().toISOString().slice(0, 10),
      pm2_5: pm25,
      pm10,
      no2,
      so2,
      co_mg_m3: co,
      o3,
      nh3,
      pb,
      cpcb_aqi: cpcb.aqi,
      category: cpcb.category,
      color: cpcb.color,
      dominant_pollutant: cpcb.dominantPollutant,
      source: sourceName,
    });
  }
  return stations;
}

export function loadLocalCpcbStations(rootDir) {
  const dir = path.join(rootDir, 'data', 'raw', 'cpcb');
  if (!fs.existsSync(dir)) return [];
  const files = fs.readdirSync(dir).filter(f => f.toLowerCase().endsWith('.csv'));
  const all = [];
  for (const f of files) {
    const txt = fs.readFileSync(path.join(dir, f), 'utf8');
    all.push(...parseCpcbCsvText(txt, `Local CSV (${f})`));
  }
  return all;
}

export async function fetchOpenAqStations(bounds, apiKey) {
  const bbox = `${bounds.lonMin},${bounds.latMin},${bounds.lonMax},${bounds.latMax}`;
  const url = `https://api.openaq.org/v3/locations?bbox=${bbox}&limit=40`;
  const res = await fetch(url, {
    headers: { 'X-API-Key': apiKey, Accept: 'application/json' },
    signal: AbortSignal.timeout(15000),
  });
  if (!res.ok) throw new Error(`OpenAQ HTTP ${res.status}`);
  const json = await res.json();
  const locs = json.results || [];
  // Fetch latest measurements for up to 20 locations
  const top = locs.slice(0, 20);
  const latest = await Promise.allSettled(
    top.map(async loc => {
      const lr = await fetch(`https://api.openaq.org/v3/locations/${loc.id}/latest`, {
        headers: { 'X-API-Key': apiKey, Accept: 'application/json' },
        signal: AbortSignal.timeout(10000),
      });
      if (!lr.ok) return null;
      const ld = await lr.json();
      const sensorMap = new Map((loc.sensors || []).map(s => [s.id, s.parameter?.name]));
      const vals = {};
      for (const m of ld.results || []) {
        const pName = sensorMap.get(m.sensorsId);
        if (pName && Number.isFinite(m.value)) vals[pName] = m.value;
      }
      const cpcb = computeCpcbAqi({
        pm2_5: vals.pm25 ?? null,
        pm10: vals.pm10 ?? null,
        no2: vals.no2 ?? null,
        so2: vals.so2 ?? null,
        co_mg_m3: vals.co !== undefined ? vals.co / 1000 : null,
        o3: vals.o3 ?? null,
      });
      return {
        station: loc.name || `OpenAQ-${loc.id}`,
        lat: round(loc.coordinates?.latitude, 4),
        lon: round(loc.coordinates?.longitude, 4),
        date: (ld.results?.[0]?.datetime?.utc || '').slice(0, 16),
        pm2_5: vals.pm25 ?? null,
        pm10: vals.pm10 ?? null,
        no2: vals.no2 ?? null,
        so2: vals.so2 ?? null,
        o3: vals.o3 ?? null,
        cpcb_aqi: cpcb.aqi,
        category: cpcb.category,
        color: cpcb.color,
        dominant_pollutant: cpcb.dominantPollutant,
        source: 'OpenAQ v3 Live',
      };
    })
  );
  return latest
    .filter(r => r.status === 'fulfilled' && r.value && Number.isFinite(r.value.lat) && Number.isFinite(r.value.lon))
    .map(r => r.value);
}

export async function fetchWaqiStations(bounds, token) {
  const url = `https://api.waqi.info/map/bounds/?latlng=${bounds.latMin},${bounds.lonMin},${bounds.latMax},${bounds.lonMax}&token=${encodeURIComponent(token)}`;
  const res = await fetch(url, { signal: AbortSignal.timeout(15000) });
  if (!res.ok) throw new Error(`WAQI HTTP ${res.status}`);
  const json = await res.json();
  if (json.status !== 'ok') throw new Error(`WAQI: ${json.data || 'error'}`);
  return (json.data || [])
    .filter(d => d.aqi && d.aqi !== '-' && Number.isFinite(Number(d.aqi)))
    .map(d => {
      const aqi = Number(d.aqi);
      const cpcb = computeCpcbAqi({ pm2_5: null });
      return {
        station: d.station?.name || `WAQI-${d.uid}`,
        lat: round(d.lat, 4),
        lon: round(d.lon, 4),
        date: (d.station?.time || '').slice(0, 16),
        pm2_5: null,
        cpcb_aqi: aqi,
        category: aqi <= 50 ? 'Good' : aqi <= 100 ? 'Satisfactory' : aqi <= 200 ? 'Moderate' : aqi <= 300 ? 'Poor' : aqi <= 400 ? 'Very Poor' : 'Severe',
        color: aqi <= 50 ? '#00c853' : aqi <= 100 ? '#aeea00' : aqi <= 200 ? '#ffd600' : aqi <= 300 ? '#ff6d00' : aqi <= 400 ? '#dd2c00' : '#8e0000',
        dominant_pollutant: 'CPCB/WAQI',
        source: 'WAQI Live Station',
      };
    });
}

export function validateAgainstGrid(stations, grid) {
  if (!stations.length || !grid?.length) {
    return { pairedCount: 0, stations: [], metrics: null };
  }

  const paired = stations.map(st => {
    let best = grid[0];
    let bestKm = Infinity;
    for (const g of grid) {
      const km = haversineKm(st.lat, st.lon, g.lat, g.lon);
      if (km < bestKm) {
        bestKm = km;
        best = g;
      }
    }
    const pmErr = st.pm2_5 !== null && Number.isFinite(best.pm2_5) ? round(best.pm2_5 - st.pm2_5, 1) : null;
    const aqiErr = Number.isFinite(st.cpcb_aqi) && Number.isFinite(best.cpcb_aqi) ? Math.round(best.cpcb_aqi - st.cpcb_aqi) : null;
    return {
      ...st,
      matched_cell: { lat: best.lat, lon: best.lon, cpcb_aqi: best.cpcb_aqi, pm2_5: best.pm2_5 },
      distance_km: round(bestKm, 1),
      pm25_residual: pmErr,
      aqi_residual: aqiErr,
    };
  });

  const pmPairs = paired.filter(p => p.pm2_5 !== null && Number.isFinite(p.matched_cell.pm2_5));
  const aqiPairs = paired.filter(p => Number.isFinite(p.cpcb_aqi) && Number.isFinite(p.matched_cell.cpcb_aqi));

  const calc = (pairs, getObs, getPred) => {
    if (!pairs.length) return null;
    const obs = pairs.map(getObs);
    const pred = pairs.map(getPred);
    const n = pairs.length;
    const sse = obs.reduce((s, o, i) => s + (pred[i] - o) ** 2, 0);
    const sae = obs.reduce((s, o, i) => s + Math.abs(pred[i] - o), 0);
    const bias = obs.reduce((s, o, i) => s + (pred[i] - o), 0) / n;
    const meanO = obs.reduce((s, v) => s + v, 0) / n;
    const sst = obs.reduce((s, v) => s + (v - meanO) ** 2, 0);
    return {
      n,
      rmse: round(Math.sqrt(sse / n), 2),
      mae: round(sae / n, 2),
      bias: round(bias, 2),
      r2: sst > 0 ? round(1 - sse / sst, 3) : null,
    };
  };

  return {
    pairedCount: paired.length,
    stations: paired,
    metrics: {
      pm25: calc(pmPairs, p => p.pm2_5, p => p.matched_cell.pm2_5),
      aqi: calc(aqiPairs, p => p.cpcb_aqi, p => p.matched_cell.cpcb_aqi),
    },
  };
}
