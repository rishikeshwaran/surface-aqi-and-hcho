import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { computeCpcbAqi, windToUV, windDirLabel } from './aqi.mjs';
import { evaluateLiveModels } from './ml.mjs';
import { fetchSentinel5POverpasses, getGibsLayers } from './satellite.mjs';
import {
  parseCpcbCsvText,
  loadLocalCpcbStations,
  fetchOpenAqStations,
  fetchWaqiStations,
  validateAgainstGrid,
} from './ground.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');

// Load .env for local Node execution (never overrides platform env vars like Vercel)
const envPath = path.join(ROOT, '.env');
if (fs.existsSync(envPath)) {
  for (const line of fs.readFileSync(envPath, 'utf8').split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$/);
    if (m && !process.env[m[1]]) process.env[m[1]] = m[2].replace(/^['"]|['"]$/g, '');
  }
}
const DIST_DIR = path.join(ROOT, 'dist');
const PORT = Number(process.env.PORT || 3001);
const CACHE_TTL_MS = 10 * 60 * 1000; // 10 minutes
const USER_AGENT = 'SkyAQI-Live/1.0 (+https://github.com/skyaqi)';

const SCOPES = {
  punjab: {
    id: 'punjab',
    label: 'Punjab, India',
    bounds: { latMin: 29.5, latMax: 32.6, lonMin: 73.8, lonMax: 77.0 },
    center: { lat: 31.1, lon: 75.3 },
    gridRows: 6,
    gridCols: 6,
  },
  'nw-india': {
    id: 'nw-india',
    label: 'NW India (Punjab · Haryana · NCR)',
    bounds: { latMin: 27.5, latMax: 33.4, lonMin: 72.5, lonMax: 78.4 },
    center: { lat: 30.3, lon: 75.8 },
    gridRows: 7,
    gridCols: 7,
  },
  'tamil-nadu': {
    id: 'tamil-nadu',
    label: 'Tamil Nadu, India',
    bounds: { latMin: 8.1, latMax: 13.55, lonMin: 76.25, lonMax: 80.35 },
    center: { lat: 10.95, lon: 78.4 },
    gridRows: 7,
    gridCols: 6,
  },
  'all-india': {
    id: 'all-india',
    label: 'All India',
    bounds: { latMin: 8.0, latMax: 34.5, lonMin: 68.5, lonMax: 92.5 },
    center: { lat: 21.5, lon: 79.0 },
    gridRows: 7,
    gridCols: 7,
  },
};

const INDIAN_CITIES = [
  { name: 'Chennai',     state: 'Tamil Nadu',   lat: 13.08, lon: 80.27 },
  { name: 'Delhi',       state: 'Delhi NCR',    lat: 28.61, lon: 77.21 },
  { name: 'Mumbai',      state: 'Maharashtra',  lat: 19.08, lon: 72.88 },
  { name: 'Kolkata',     state: 'West Bengal',  lat: 22.57, lon: 88.36 },
  { name: 'Bengaluru',   state: 'Karnataka',    lat: 12.97, lon: 77.59 },
  { name: 'Hyderabad',   state: 'Telangana',    lat: 17.39, lon: 78.49 },
  { name: 'Ahmedabad',   state: 'Gujarat',      lat: 23.02, lon: 72.57 },
  { name: 'Pune',        state: 'Maharashtra',  lat: 18.52, lon: 73.86 },
  { name: 'Lucknow',     state: 'Uttar Pradesh',lat: 26.85, lon: 80.95 },
  { name: 'Chandigarh',  state: 'Punjab / UT',  lat: 30.73, lon: 76.78 },
  { name: 'Amritsar',    state: 'Punjab',       lat: 31.63, lon: 74.87 },
  { name: 'Coimbatore',  state: 'Tamil Nadu',   lat: 11.02, lon: 76.96 },
  { name: 'Madurai',     state: 'Tamil Nadu',   lat: 9.93,  lon: 78.12 },
];

const FIRMS_FEEDS = [
  {
    id: 'N20',
    label: 'NOAA-20 VIIRS C2',
    url: 'https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_South_Asia_7d.csv',
  },
  {
    id: 'N21',
    label: 'NOAA-21 VIIRS C2',
    url: 'https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-21-viirs-c2/csv/J2_VIIRS_C2_South_Asia_7d.csv',
  },
  {
    id: 'MODIS',
    label: 'MODIS C6.1',
    url: 'https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv',
  },
  {
    id: 'SNPP',
    label: 'Suomi-NPP VIIRS C2',
    url: 'https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_South_Asia_7d.csv',
  },
];

// Simple in-memory TTL cache + uploaded CPCB ground stations store
const cache = new Map();
let uploadedGroundStations = [];
function getCached(key, force = false) {
  if (force) return null;
  const entry = cache.get(key);
  if (!entry) return null;
  if (Date.now() - entry.ts > CACHE_TTL_MS) return null;
  return entry;
}
function setCached(key, data) {
  const entry = { ts: Date.now(), data };
  cache.set(key, entry);
  return entry;
}

function buildGrid(scope) {
  const { latMin, latMax, lonMin, lonMax } = scope.bounds;
  const points = [];
  const dLat = (latMax - latMin) / (scope.gridRows - 1);
  const dLon = (lonMax - lonMin) / (scope.gridCols - 1);
  for (let r = 0; r < scope.gridRows; r++) {
    for (let c = 0; c < scope.gridCols; c++) {
      points.push({
        lat: Number((latMin + r * dLat).toFixed(2)),
        lon: Number((lonMin + c * dLon).toFixed(2)),
      });
    }
  }
  return points;
}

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

function pearsonR(xs, ys) {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return null;
  const mx = xs.slice(0, n).reduce((s, v) => s + v, 0) / n;
  const my = ys.slice(0, n).reduce((s, v) => s + v, 0) / n;
  let num = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  if (dx2 === 0 || dy2 === 0) return 0;
  return Number((num / Math.sqrt(dx2 * dy2)).toFixed(3));
}

async function fetchJson(url, timeoutMs = 25000) {
  const res = await fetch(url, {
    headers: { 'User-Agent': USER_AGENT, Accept: 'application/json' },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} from ${url}`);
  return res.json();
}

async function fetchText(url, timeoutMs = 30000) {
  const res = await fetch(url, {
    headers: { 'User-Agent': USER_AGENT, Accept: 'text/csv,text/plain,*/*' },
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} from ${url}`);
  return res.text();
}

function findNearestHourIndex(times, targetIso) {
  if (!times || !times.length) return 0;
  if (!targetIso) return times.length - 1;
  const prefix = targetIso.slice(0, 13);
  const exact = times.findIndex(t => t.slice(0, 13) === prefix);
  return exact !== -1 ? exact : times.length - 1;
}

function safeMean(arr) {
  const valid = arr.filter(v => Number.isFinite(v));
  if (!valid.length) return 0;
  return valid.reduce((s, v) => s + v, 0) / valid.length;
}

function round(v, d = 1) {
  if (!Number.isFinite(v)) return null;
  const f = 10 ** d;
  return Math.round(v * f) / f;
}

function dayDiff(dateLater, dateEarlier) {
  const t1 = Date.parse(dateLater + 'T00:00:00Z');
  const t2 = Date.parse(dateEarlier + 'T00:00:00Z');
  if (Number.isNaN(t1) || Number.isNaN(t2)) return 999;
  return Math.round((t1 - t2) / 86400000);
}

async function fetchOpenMeteoBundle(scopeKey, force = false) {
  const scope = SCOPES[scopeKey] || SCOPES.punjab;
  const cacheKey = `om:${scope.id}`;
  const hit = getCached(cacheKey, force);
  if (hit) return { ...hit.data, cacheHit: true, cacheAgeSec: Math.round((Date.now() - hit.ts) / 1000) };

  const gridPts = buildGrid(scope);
  const lats = gridPts.map(p => p.lat).join(',');
  const lons = gridPts.map(p => p.lon).join(',');

  const aqUrl =
    `https://air-quality-api.open-meteo.com/v1/air-quality` +
    `?latitude=${lats}&longitude=${lons}` +
    `&current=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,ammonia,aerosol_optical_depth,dust,us_aqi,european_aqi` +
    `&hourly=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,aerosol_optical_depth,formaldehyde` +
    `&past_days=6&forecast_days=1&timezone=Asia/Kolkata`;

  const wxUrl =
    `https://api.open-meteo.com/v1/forecast` +
    `?latitude=${lats}&longitude=${lons}` +
    `&current=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m,wind_direction_10m,surface_pressure` +
    `&hourly=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m,wind_direction_10m,boundary_layer_height,surface_pressure` +
    `&past_days=6&forecast_days=1&timezone=Asia/Kolkata`;

  const [aqRaw, wxRaw] = await Promise.all([fetchJson(aqUrl, 25000), fetchJson(wxUrl, 25000)]);
  const aqArr = Array.isArray(aqRaw) ? aqRaw : [aqRaw];
  const wxArr = Array.isArray(wxRaw) ? wxRaw : [wxRaw];

  const fetchedAt = new Date().toISOString();
  const sampleAqCurrentTime = aqArr[0]?.current?.time || '';
  const sampleWxCurrentTime = wxArr[0]?.current?.time || '';

  const grid = [];
  const mlSamples = [];
  const hchoDailyRecords = [];
  const dailyPrecipMap = new Map();

  for (let i = 0; i < gridPts.length; i++) {
    const pt = gridPts[i];
    const aq = aqArr[i];
    const wx = wxArr[i];
    if (!aq || !wx) continue;

    const ac = aq.current || {};
    const wc = wx.current || {};
    const ah = aq.hourly || {};
    const wh = wx.hourly || {};

    const hIdx = findNearestHourIndex(ah.time, ac.time);
    const wIdx = findNearestHourIndex(wh.time, wc.time);

    const coUg = Number(ac.carbon_monoxide ?? ah.carbon_monoxide?.[hIdx] ?? 0);
    const coMg = coUg / 1000;
    const pm25 = Number(ac.pm2_5 ?? ah.pm2_5?.[hIdx] ?? 0);
    const pm10 = Number(ac.pm10 ?? ah.pm10?.[hIdx] ?? 0);
    const no2 = Number(ac.nitrogen_dioxide ?? ah.nitrogen_dioxide?.[hIdx] ?? 0);
    const so2 = Number(ac.sulphur_dioxide ?? ah.sulphur_dioxide?.[hIdx] ?? 0);
    const o3 = Number(ac.ozone ?? ah.ozone?.[hIdx] ?? 0);
    const nh3 = ac.ammonia !== null && ac.ammonia !== undefined ? Number(ac.ammonia) : null;
    const dust = Number(ac.dust ?? 0);
    const aod = Number(ac.aerosol_optical_depth ?? ah.aerosol_optical_depth?.[hIdx] ?? 0);
    const hcho = Number(ah.formaldehyde?.[hIdx] ?? 0);
    const pblhM = Number(wh.boundary_layer_height?.[wIdx] ?? 400);
    const tempC = Number(wc.temperature_2m ?? wh.temperature_2m?.[wIdx] ?? 20);
    const rhPct = Number(wc.relative_humidity_2m ?? wh.relative_humidity_2m?.[wIdx] ?? 50);
    const pressureHpa = Number(wc.surface_pressure ?? wh.surface_pressure?.[wIdx] ?? 1000);
    const precipMm = Number(wc.precipitation ?? wh.precipitation?.[wIdx] ?? 0);
    const cloudPct = Number(wc.cloud_cover ?? wh.cloud_cover?.[wIdx] ?? 0);

    const wind = windToUV(
      wc.wind_speed_10m ?? wh.wind_speed_10m?.[wIdx],
      wc.wind_direction_10m ?? wh.wind_direction_10m?.[wIdx]
    );
    const pblhKm = Math.max(pblhM / 1000, 0.15);
    const pblhCorrectedAod = aod / pblhKm;

    const cpcb = computeCpcbAqi({ pm2_5: pm25, pm10, no2, so2, co_mg_m3: coMg, o3, nh3 });

    // Transparent physical confidence heuristic including cloud cover (per ISRO PS3 §2.4)
    let confidence = 'high';
    const confReasons = [];
    if (cpcb.validPollutants < 5) confReasons.push('limited pollutants');
    if (pblhM < 120 || pblhM > 2200) confReasons.push('extreme PBLH');
    if (aod > 1.2) confReasons.push('extreme AOD');
    if (cloudPct >= 75) confReasons.push('high cloud cover');
    if (confReasons.length > 0) confidence = 'medium';

    grid.push({
      lat: pt.lat,
      lon: pt.lon,
      cpcb_aqi: cpcb.aqi,
      us_aqi: ac.us_aqi ?? null,
      eu_aqi: ac.european_aqi ?? null,
      category: cpcb.category,
      color: cpcb.color,
      dominant_pollutant: cpcb.dominantPollutant,
      dominant_key: cpcb.dominantKey,
      sub_indices: cpcb.subIndices,
      pm2_5: round(pm25, 1),
      pm10: round(pm10, 1),
      co_mg_m3: round(coMg, 2),
      co_ug_m3: round(coUg, 0),
      no2: round(no2, 1),
      so2: round(so2, 1),
      o3: round(o3, 1),
      nh3: nh3 !== null ? round(nh3, 1) : null,
      dust: round(dust, 1),
      aod: round(aod, 3),
      hcho: round(hcho, 2),
      pblh_m: round(pblhM, 0),
      pblh_corrected_aod: round(pblhCorrectedAod, 3),
      temp_c: round(tempC, 1),
      rh_pct: round(rhPct, 0),
      pressure_hpa: round(pressureHpa, 1),
      precipitation_mm: round(precipMm, 2),
      cloud_cover_pct: round(cloudPct, 0),
      wind_speed_ms: round(wind.speedMs, 2),
      wind_dir_deg: round(wind.fromDeg, 0),
      wind_to_deg: round(wind.toDeg, 0),
      wind_dir_label: windDirLabel(wind.fromDeg),
      u_wind: round(wind.u, 3),
      v_wind: round(wind.v, 3),
      confidence,
      confidence_note: confReasons.length ? confReasons.join(', ') : 'clear/well-mixed',
    });

    // Paired hourly samples (every 6th hour, excluding forecast) for live 5-fold CV
    const times = ah.time || [];
    for (let t = 0; t < times.length; t += 6) {
      if (t > hIdx) break;
      const pVal = Number(ah.pm2_5?.[t]);
      const aVal = Number(ah.aerosol_optical_depth?.[t]);
      const bVal = Number(wh.boundary_layer_height?.[t]);
      if (!Number.isFinite(pVal) || !Number.isFinite(aVal) || !Number.isFinite(bVal)) continue;
      mlSamples.push({
        pm2_5: pVal,
        aod: aVal,
        pblh_m: bVal,
        pblh_corrected_aod: aVal / Math.max(bVal / 1000, 0.15),
        no2: Number(ah.nitrogen_dioxide?.[t] ?? 0),
        co_mg_m3: Number(ah.carbon_monoxide?.[t] ?? 0) / 1000,
        hcho: Number(ah.formaldehyde?.[t] ?? 0),
        temp_c: Number(wh.temperature_2m?.[t] ?? 20),
        rh_pct: Number(wh.relative_humidity_2m?.[t] ?? 50),
        wind_speed_ms: Number(wh.wind_speed_10m?.[t] ?? 0) / 3.6,
        pressure_hpa: Number(wh.surface_pressure?.[t] ?? 1000),
        precip_mm: Number(wh.precipitation?.[t] ?? 0),
        cloud_cover_pct: Number(wh.cloud_cover?.[t] ?? 0),
      });
    }

    // Track daily precipitation across region
    const wTimes = wh.time || [];
    for (let t = 0; t < wTimes.length; t++) {
      const date = wTimes[t].slice(0, 10);
      const pv = Number(wh.precipitation?.[t]);
      if (Number.isFinite(pv)) {
        if (!dailyPrecipMap.has(date)) dailyPrecipMap.set(date, []);
        dailyPrecipMap.get(date).push(pv);
      }
    }

    // Aggregate daily mean HCHO per grid cell over the 7-day window
    const byDate = new Map();
    for (let t = 0; t < times.length; t++) {
      const val = Number(ah.formaldehyde?.[t]);
      if (!Number.isFinite(val)) continue;
      const date = times[t].slice(0, 10);
      if (!byDate.has(date)) byDate.set(date, []);
      byDate.get(date).push(val);
    }
    const cellDaily = [];
    for (const [date, vals] of byDate.entries()) {
      cellDaily.push({ date, hcho: safeMean(vals), maxHcho: Math.max(...vals) });
    }
    const cellMean = safeMean(cellDaily.map(d => d.hcho));
    const cellVar = safeMean(cellDaily.map(d => (d.hcho - cellMean) ** 2));
    const cellStd = Math.sqrt(cellVar);
    for (const d of cellDaily) {
      const delta = d.hcho - cellMean;
      const zScore = delta / Math.max(cellStd, 0.4);
      hchoDailyRecords.push({
        lat: pt.lat,
        lon: pt.lon,
        date: d.date,
        hcho: round(d.hcho, 2),
        max_hcho: round(d.maxHcho, 2),
        baseline: round(cellMean, 2),
        hcho_delta: round(delta, 2),
        hcho_zscore: round(zScore, 2),
        is_hotspot: zScore >= 1.15 && d.hcho >= 5.0 ? 1 : 0,
      });
    }
  }

  // Pick center grid cell for 24-hour trends
  let centerIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < gridPts.length; i++) {
    const d = (gridPts[i].lat - scope.center.lat) ** 2 + (gridPts[i].lon - scope.center.lon) ** 2;
    if (d < bestDist) {
      bestDist = d;
      centerIdx = i;
    }
  }
  const cAq = aqArr[centerIdx];
  const cWx = wxArr[centerIdx];
  const cHIdx = findNearestHourIndex(cAq?.hourly?.time, cAq?.current?.time);
  const startIdx = Math.max(0, cHIdx - 23);

  const trend24h = [];
  const hourlyWind24h = [];
  for (let t = startIdx; t <= cHIdx; t++) {
    const timeIso = cAq.hourly.time[t];
    const hourLabel = timeIso ? timeIso.slice(11, 16) : '';
    const pm25 = Number(cAq.hourly.pm2_5?.[t] ?? 0);
    const pm10 = Number(cAq.hourly.pm10?.[t] ?? 0);
    const coMg = Number(cAq.hourly.carbon_monoxide?.[t] ?? 0) / 1000;
    const no2 = Number(cAq.hourly.nitrogen_dioxide?.[t] ?? 0);
    const so2 = Number(cAq.hourly.sulphur_dioxide?.[t] ?? 0);
    const o3 = Number(cAq.hourly.ozone?.[t] ?? 0);
    const aod = Number(cAq.hourly.aerosol_optical_depth?.[t] ?? 0);
    const hcho = Number(cAq.hourly.formaldehyde?.[t] ?? 0);
    const pblh = Number(cWx.hourly.boundary_layer_height?.[t] ?? 0);
    const cpcb = computeCpcbAqi({ pm2_5: pm25, pm10, no2, so2, co_mg_m3: coMg, o3 });

    trend24h.push({
      time: timeIso,
      label: t === cHIdx ? 'Now' : hourLabel,
      aqi: cpcb.aqi,
      pm2_5: round(pm25, 1),
      pm10: round(pm10, 1),
      aod: round(aod, 3),
      hcho: round(hcho, 2),
      pblh_m: round(pblh, 0),
    });

    const w = windToUV(cWx.hourly.wind_speed_10m?.[t], cWx.hourly.wind_direction_10m?.[t]);
    hourlyWind24h.push({
      time: timeIso,
      label: t === cHIdx ? 'Now' : hourLabel.slice(0, 2) + 'h',
      speed_ms: round(w.speedMs, 1),
      from_deg: round(w.fromDeg, 0),
      to_deg: round(w.toDeg, 0),
      dir_label: windDirLabel(w.fromDeg),
    });
  }

  const aqis = grid.map(g => g.cpcb_aqi);
  const avgAqi = Math.round(safeMean(aqis));
  const maxAqi = aqis.length ? Math.max(...aqis) : 0;
  const minAqi = aqis.length ? Math.min(...aqis) : 0;
  const poorPlus = grid.filter(g => g.cpcb_aqi > 200).length;
  const pctPoorPlus = grid.length ? Math.round((poorPlus / grid.length) * 100) : 0;

  const domCounts = {};
  for (const g of grid) domCounts[g.dominant_pollutant] = (domCounts[g.dominant_pollutant] || 0) + 1;
  const dominantPollutant = Object.entries(domCounts).sort((a, b) => b[1] - a[1])[0]?.[0] || 'PM2.5';

  const regionPollutants = {
    pm2_5: round(safeMean(grid.map(g => g.pm2_5)), 1),
    pm10: round(safeMean(grid.map(g => g.pm10)), 1),
    co_mg_m3: round(safeMean(grid.map(g => g.co_mg_m3)), 2),
    so2: round(safeMean(grid.map(g => g.so2)), 1),
    no2: round(safeMean(grid.map(g => g.no2)), 1),
    o3: round(safeMean(grid.map(g => g.o3)), 1),
    nh3: grid.some(g => g.nh3 !== null) ? round(safeMean(grid.map(g => g.nh3).filter(v => v !== null)), 1) : null,
    pb: null, // Lead (Pb) requires physical filter sampling / lab analysis
    dust: round(safeMean(grid.map(g => g.dust)), 1),
    hcho: round(safeMean(grid.map(g => g.hcho)), 2),
  };

  const meanU = safeMean(grid.map(g => g.u_wind));
  const meanV = safeMean(grid.map(g => g.v_wind));
  const meanVecSpeed = Math.sqrt(meanU * meanU + meanV * meanV);
  const meanToDeg = (((Math.atan2(meanU, meanV) * 180) / Math.PI) + 360) % 360;
  const meanFromDeg = (meanToDeg + 180) % 360;

  const dailyPrecip = {};
  for (const [date, vals] of dailyPrecipMap.entries()) {
    dailyPrecip[date] = round(vals.reduce((s, v) => s + v, 0) / Math.max(grid.length, 1), 2);
  }

  const modelMetrics = evaluateLiveModels(mlSamples);

  const payload = {
    scope: scope.id,
    scopeLabel: scope.label,
    bounds: scope.bounds,
    center: scope.center,
    fetchedAt,
    dataTimeAq: sampleAqCurrentTime,
    dataTimeWx: sampleWxCurrentTime,
    timezone: 'Asia/Kolkata',
    sources: [
      { id: 'open-meteo-aq', name: 'Open-Meteo Air Quality (Copernicus CAMS)', status: 'live', count: grid.length },
      { id: 'open-meteo-wx', name: 'Open-Meteo Weather (PBLH · Wind · Precip · Cloud)', status: 'live', count: grid.length },
    ],
    gibsLayers: getGibsLayers(),
    stats: {
      avgAqi,
      maxAqi,
      minAqi,
      pctPoorPlus,
      cellCount: grid.length,
      dominantPollutant,
      meanAod: round(safeMean(grid.map(g => g.aod)), 3),
      meanPblh: round(safeMean(grid.map(g => g.pblh_m)), 0),
      meanHcho: round(safeMean(grid.map(g => g.hcho)), 2),
      meanTemp: round(safeMean(grid.map(g => g.temp_c)), 1),
      meanRh: round(safeMean(grid.map(g => g.rh_pct)), 0),
      meanPrecip: round(safeMean(grid.map(g => g.precipitation_mm)), 2),
      meanCloud: round(safeMean(grid.map(g => g.cloud_cover_pct)), 0),
      highConfCount: grid.filter(g => g.confidence === 'high').length,
      medConfCount: grid.filter(g => g.confidence === 'medium').length,
    },
    regionPollutants,
    grid,
    trend24h,
    wind: {
      avgSpeedMs: round(safeMean(grid.map(g => g.wind_speed_ms)), 2),
      vectorSpeedMs: round(meanVecSpeed, 2),
      fromDeg: round(meanFromDeg, 0),
      toDeg: round(meanToDeg, 0),
      fromDirLabel: windDirLabel(meanFromDeg),
      toDirLabel: windDirLabel(meanToDeg),
      field: grid.map(g => ({
        lat: g.lat,
        lon: g.lon,
        u: g.u_wind,
        v: g.v_wind,
        speed_ms: g.wind_speed_ms,
        from_deg: g.wind_dir_deg,
        to_deg: g.wind_to_deg,
        dir_label: g.wind_dir_label,
      })),
      hourly24h: hourlyWind24h,
    },
    hchoDailyRecords,
    dailyPrecip,
    modelMetrics,
    cacheHit: false,
    cacheAgeSec: 0,
  };

  setCached(cacheKey, payload);
  return payload;
}

function parseFirmsCsv(text, feedId, bounds) {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const header = lines[0].split(',').map(h => h.trim());
  const idx = name => header.indexOf(name);
  const iLat = idx('latitude');
  const iLon = idx('longitude');
  const iDate = idx('acq_date');
  const iTime = idx('acq_time');
  const iSat = idx('satellite');
  const iConf = idx('confidence');
  const iFrp = idx('frp');
  const iDay = idx('daynight');
  const iBright = idx('bright_ti4') !== -1 ? idx('bright_ti4') : idx('brightness');

  const out = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',');
    if (cols.length < 5) continue;
    const lat = Number(cols[iLat]);
    const lon = Number(cols[iLon]);
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) continue;
    if (lat < bounds.latMin || lat > bounds.latMax || lon < bounds.lonMin || lon > bounds.lonMax) continue;

    out.push({
      lat: round(lat, 4),
      lon: round(lon, 4),
      date: cols[iDate] || '',
      time_utc: cols[iTime] || '',
      satellite: cols[iSat] || feedId,
      source: feedId,
      confidence: cols[iConf] || 'n/a',
      frp: round(Number(cols[iFrp] || 0), 1),
      brightness: round(Number(cols[iBright] || 0), 1),
      daynight: cols[iDay] || '',
    });
  }
  return out;
}

async function fetchFiresRaw(force = false) {
  const cacheKey = 'firms:india-7d';
  const hit = getCached(cacheKey, force);
  if (hit) return { ...hit.data, cacheHit: true, cacheAgeSec: Math.round((Date.now() - hit.ts) / 1000) };

  const wideBounds = { latMin: 6.0, latMax: 36.0, lonMin: 68.0, lonMax: 95.0 };
  const results = await Promise.allSettled(
    FIRMS_FEEDS.map(async feed => {
      const text = await fetchText(feed.url, 30000);
      return { feed, rows: parseFirmsCsv(text, feed.id, wideBounds) };
    })
  );

  const fires = [];
  const sourceStatus = [];
  const seen = new Set();

  for (let i = 0; i < FIRMS_FEEDS.length; i++) {
    const feed = FIRMS_FEEDS[i];
    const r = results[i];
    if (r.status === 'fulfilled') {
      let added = 0;
      for (const row of r.value.rows) {
        const dedupKey = `${row.source}|${row.date}|${row.time_utc}|${row.lat.toFixed(3)}|${row.lon.toFixed(3)}`;
        if (seen.has(dedupKey)) continue;
        seen.add(dedupKey);
        fires.push(row);
        added++;
      }
      sourceStatus.push({ id: feed.id, name: feed.label, status: 'live', count: added });
    } else {
      sourceStatus.push({
        id: feed.id,
        name: feed.label,
        status: 'error',
        error: r.reason?.message || 'Fetch failed',
        count: 0,
      });
    }
  }

  const data = { fetchedAt: new Date().toISOString(), fires, sourceStatus, cacheHit: false, cacheAgeSec: 0 };
  setCached(cacheKey, data);
  return data;
}

async function getFiresAndHcho(scopeKey, force = false) {
  const scope = SCOPES[scopeKey] || SCOPES.punjab;
  const [om, firms] = await Promise.all([fetchOpenMeteoBundle(scope.id, force), fetchFiresRaw(force)]);

  const { latMin, latMax, lonMin, lonMax } = scope.bounds;
  const fires = firms.fires.filter(
    f => f.lat >= latMin && f.lat <= latMax && f.lon >= lonMin && f.lon <= lonMax
  );

  // Build sorted date list
  const dateSet = new Set();
  for (const r of om.hchoDailyRecords) dateSet.add(r.date);
  for (const f of fires) if (f.date) dateSet.add(f.date);
  const dates = Array.from(dateSet).sort();

  const bySource = {};
  const byDateFires = {};
  const byDateFrp = {};
  let totalFrp = 0;
  for (const f of fires) {
    bySource[f.source] = (bySource[f.source] || 0) + 1;
    byDateFires[f.date] = (byDateFires[f.date] || 0) + 1;
    byDateFrp[f.date] = (byDateFrp[f.date] || 0) + (Number(f.frp) || 0);
    totalFrp += Number(f.frp) || 0;
  }
  const peakEntry = Object.entries(byDateFires).sort((a, b) => b[1] - a[1])[0];

  // Enrich each HCHO hotspot with nearest fire distance (0–2d prior) + likely source attribution
  const sourceCounts = { 'Biomass / Fire-Driven': 0, 'Regional Smoke Transport': 0, 'Urban / Industrial / Biogenic': 0 };
  const enrichedHcho = om.hchoDailyRecords.map(r => {
    if (r.is_hotspot !== 1) return r;
    let nearestKm = Infinity;
    let nearestLag = null;
    for (const f of fires) {
      const lag = dayDiff(r.date, f.date);
      if (lag < 0 || lag > 2) continue;
      // Fast bbox pre-filter (~3 deg ≈ 330 km)
      if (Math.abs(f.lat - r.lat) > 3.0 || Math.abs(f.lon - r.lon) > 3.2) continue;
      const dist = haversineKm(r.lat, r.lon, f.lat, f.lon);
      if (dist < nearestKm) {
        nearestKm = dist;
        nearestLag = lag;
      }
    }
    let likelySource = 'Urban / Industrial / Biogenic';
    if (nearestKm <= 100) likelySource = 'Biomass / Fire-Driven';
    else if (nearestKm <= 250) likelySource = 'Regional Smoke Transport';
    sourceCounts[likelySource]++;
    return {
      ...r,
      nearest_fire_km: Number.isFinite(nearestKm) ? Math.round(nearestKm) : null,
      nearest_fire_lag_days: nearestLag,
      likely_source: likelySource,
    };
  });

  // Daily summary series + quantitative Lag 0..3d Pearson correlation (Fires & FRP vs HCHO)
  const hchoByDate = {};
  for (const r of enrichedHcho) {
    if (!hchoByDate[r.date]) hchoByDate[r.date] = { vals: [], hotspots: 0 };
    hchoByDate[r.date].vals.push(r.hcho);
    if (r.is_hotspot === 1) hchoByDate[r.date].hotspots++;
  }
  const dailySeries = dates.map(date => ({
    date,
    fires: byDateFires[date] || 0,
    frp: round(byDateFrp[date] || 0, 1),
    meanHcho: hchoByDate[date] ? round(safeMean(hchoByDate[date].vals), 2) : 0,
    hotspots: hchoByDate[date]?.hotspots || 0,
    precipMm: om.dailyPrecip?.[date] ?? 0,
  }));

  const lagCorrelations = [0, 1, 2, 3].map(lag => {
    const fArr = [];
    const frpArr = [];
    const hArr = [];
    for (let i = 0; i + lag < dailySeries.length; i++) {
      fArr.push(dailySeries[i].fires);
      frpArr.push(dailySeries[i].frp);
      hArr.push(dailySeries[i + lag].meanHcho);
    }
    return {
      lagDays: lag,
      label: lag === 0 ? 'Lag 0d' : `Lag +${lag}d`,
      rFires: pearsonR(fArr, hArr),
      rFrp: pearsonR(frpArr, hArr),
      pairs: fArr.length,
    };
  });

  const bestLag = [...lagCorrelations]
    .filter(l => l.rFires !== null)
    .sort((a, b) => Math.abs(b.rFires) - Math.abs(a.rFires))[0] || null;

  const hotspots = enrichedHcho.filter(r => r.is_hotspot === 1);

  return {
    scope: scope.id,
    scopeLabel: scope.label,
    bounds: scope.bounds,
    center: scope.center,
    fetchedAt: new Date().toISOString(),
    dates,
    fires,
    hcho: enrichedHcho,
    dailySeries,
    correlation: {
      lags: lagCorrelations,
      strongestLag: bestLag,
      sourceAttribution: sourceCounts,
    },
    windField: om.wind.field,
    windSummary: {
      avgSpeedMs: om.wind.avgSpeedMs,
      fromDirLabel: om.wind.fromDirLabel,
      toDirLabel: om.wind.toDirLabel,
      toDeg: om.wind.toDeg,
    },
    stats: {
      totalFires: fires.length,
      totalFrp: round(totalFrp, 1),
      avgFrp: fires.length ? round(totalFrp / fires.length, 1) : 0,
      hotspotCellDays: hotspots.length,
      peakFireDate: peakEntry ? peakEntry[0] : null,
      peakFireCount: peakEntry ? peakEntry[1] : 0,
      maxHcho: enrichedHcho.length ? round(Math.max(...enrichedHcho.map(r => r.hcho)), 2) : 0,
      bySource,
    },
    sources: [
      ...firms.sourceStatus,
      { id: 'cams-hcho', name: 'Open-Meteo CAMS Formaldehyde (HCHO)', status: 'live', count: enrichedHcho.length },
    ],
    cacheHit: om.cacheHit && firms.cacheHit,
  };
}

async function getCitiesSnapshot(force = false) {
  const cacheKey = 'cities:india-live';
  const hit = getCached(cacheKey, force);
  if (hit) return { ...hit.data, cacheHit: true, cacheAgeSec: Math.round((Date.now() - hit.ts) / 1000) };

  const lats = INDIAN_CITIES.map(c => c.lat).join(',');
  const lons = INDIAN_CITIES.map(c => c.lon).join(',');
  const aqUrl =
    `https://air-quality-api.open-meteo.com/v1/air-quality` +
    `?latitude=${lats}&longitude=${lons}` +
    `&current=pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,sulphur_dioxide,ozone,aerosol_optical_depth,dust` +
    `&hourly=formaldehyde&past_days=1&forecast_days=1&timezone=Asia/Kolkata`;
  const wxUrl =
    `https://api.open-meteo.com/v1/forecast` +
    `?latitude=${lats}&longitude=${lons}` +
    `&current=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m,wind_direction_10m,surface_pressure` +
    `&hourly=boundary_layer_height&past_days=1&forecast_days=1&timezone=Asia/Kolkata`;

  const [aqRaw, wxRaw, firms] = await Promise.all([
    fetchJson(aqUrl, 25000),
    fetchJson(wxUrl, 25000),
    fetchFiresRaw(force),
  ]);

  const aqArr = Array.isArray(aqRaw) ? aqRaw : [aqRaw];
  const wxArr = Array.isArray(wxRaw) ? wxRaw : [wxRaw];

  const cities = INDIAN_CITIES.map((city, i) => {
    const aq = aqArr[i] || {};
    const wx = wxArr[i] || {};
    const ac = aq.current || {};
    const wc = wx.current || {};
    const ah = aq.hourly || {};
    const wh = wx.hourly || {};
    const hIdx = findNearestHourIndex(ah.time, ac.time);
    const wIdx = findNearestHourIndex(wh.time, wc.time);

    const coMg = Number(ac.carbon_monoxide ?? 0) / 1000;
    const pm25 = Number(ac.pm2_5 ?? 0);
    const pm10 = Number(ac.pm10 ?? 0);
    const no2 = Number(ac.nitrogen_dioxide ?? 0);
    const so2 = Number(ac.sulphur_dioxide ?? 0);
    const o3 = Number(ac.ozone ?? 0);
    const aod = Number(ac.aerosol_optical_depth ?? 0);
    const hcho = Number(ah.formaldehyde?.[hIdx] ?? 0);
    const pblhM = Number(wh.boundary_layer_height?.[wIdx] ?? 400);
    const wind = windToUV(wc.wind_speed_10m, wc.wind_direction_10m);
    const cpcb = computeCpcbAqi({ pm2_5: pm25, pm10, no2, so2, co_mg_m3: coMg, o3 });

    // Count real active fires within 150 km over last 7 days
    let nearbyFires = 0;
    let nearbyFrp = 0;
    for (const f of firms.fires) {
      if (Math.abs(f.lat - city.lat) > 1.6 || Math.abs(f.lon - city.lon) > 1.7) continue;
      if (haversineKm(city.lat, city.lon, f.lat, f.lon) <= 150) {
        nearbyFires++;
        nearbyFrp += Number(f.frp) || 0;
      }
    }

    return {
      ...city,
      cpcb_aqi: cpcb.aqi,
      category: cpcb.category,
      color: cpcb.color,
      dominant_pollutant: cpcb.dominantPollutant,
      pm2_5: round(pm25, 1),
      pm10: round(pm10, 1),
      no2: round(no2, 1),
      so2: round(so2, 1),
      co_mg_m3: round(coMg, 2),
      o3: round(o3, 1),
      dust: round(Number(ac.dust ?? 0), 1),
      aod: round(aod, 3),
      hcho: round(hcho, 2),
      pblh_m: round(pblhM, 0),
      pblh_corrected_aod: round(aod / Math.max(pblhM / 1000, 0.15), 3),
      temp_c: round(Number(wc.temperature_2m ?? 0), 1),
      rh_pct: round(Number(wc.relative_humidity_2m ?? 0), 0),
      precipitation_mm: round(Number(wc.precipitation ?? 0), 2),
      cloud_cover_pct: round(Number(wc.cloud_cover ?? 0), 0),
      wind_speed_ms: round(wind.speedMs, 2),
      wind_dir_label: windDirLabel(wind.fromDeg),
      nearby_fires_150km: nearbyFires,
      nearby_frp_mw: round(nearbyFrp, 1),
    };
  });

  const payload = {
    fetchedAt: new Date().toISOString(),
    dataTimeAq: aqArr[0]?.current?.time || '',
    dataTimeWx: wxArr[0]?.current?.time || '',
    cities,
    cacheHit: false,
    cacheAgeSec: 0,
  };
  setCached(cacheKey, payload);
  return payload;
}

function buildExportCsv(om) {
  const cols = [
    'timestamp_ist', 'lat', 'lon', 'cpcb_aqi', 'category', 'dominant_pollutant',
    'pm2_5_ug_m3', 'pm10_ug_m3', 'no2_ug_m3', 'so2_ug_m3', 'co_mg_m3', 'o3_ug_m3',
    'dust_ug_m3', 'aod', 'hcho_ug_m3', 'pblh_m', 'pblh_corrected_aod',
    'temp_c', 'rh_pct', 'pressure_hpa', 'wind_speed_ms', 'wind_dir_deg',
    'precipitation_mm', 'cloud_cover_pct', 'confidence',
  ];
  const lines = [cols.join(',')];
  for (const g of om.grid) {
    lines.push([
      om.dataTimeAq, g.lat, g.lon, g.cpcb_aqi, g.category, g.dominant_pollutant,
      g.pm2_5, g.pm10, g.no2, g.so2, g.co_mg_m3, g.o3,
      g.dust, g.aod, g.hcho, g.pblh_m, g.pblh_corrected_aod,
      g.temp_c, g.rh_pct, g.pressure_hpa, g.wind_speed_ms, g.wind_dir_deg,
      g.precipitation_mm, g.cloud_cover_pct, g.confidence,
    ].join(','));
  }
  return lines.join('\n');
}

function buildExportGeoJson(om) {
  return {
    type: 'FeatureCollection',
    metadata: {
      scope: om.scope,
      scopeLabel: om.scopeLabel,
      dataTimeAq: om.dataTimeAq,
      fetchedAt: om.fetchedAt,
      sources: om.sources.map(s => s.name),
    },
    features: om.grid.map(g => ({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [g.lon, g.lat] },
      properties: { ...g },
    })),
  };
}

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type',
  });
  res.end(body);
}

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.csv': 'text/csv; charset=utf-8',
  '.ico': 'image/x-icon',
};

function serveStatic(req, res, pathname) {
  if (!fs.existsSync(DIST_DIR)) {
    sendJson(res, 404, { error: 'Frontend build (dist/) not found. Run npm run build or use Vite dev server.' });
    return;
  }
  const safePath = pathname === '/' ? '/index.html' : pathname;
  let filePath = path.join(DIST_DIR, path.normalize(safePath));
  if (!filePath.startsWith(DIST_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    filePath = path.join(DIST_DIR, 'index.html');
  }
  const ext = path.extname(filePath).toLowerCase();
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  fs.createReadStream(filePath).pipe(res);
}

export async function handleApiRequest(req, res) {
  const url = new URL(req.url || '/', `http://${req.headers?.host || 'localhost'}`);
  const { searchParams } = url;
  const rewrittenPath = searchParams.get('__path');
  const pathname = (rewrittenPath || url.pathname || '/').replace(/\/+$/, '') || '/';

  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type',
    });
    res.end();
    return;
  }

  const rawScope = searchParams.get('scope');
  const scope = SCOPES[rawScope] ? rawScope : 'punjab';
  const force = searchParams.get('force') === 'true' || searchParams.get('force') === '1';

  try {
    if (pathname === '/api/health') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      sendJson(res, 200, {
        status: 'ok',
        runtime: process.env.VERCEL ? 'vercel-serverless' : 'node-http',
        uptimeSec: Math.round(process.uptime()),
        cacheEntries: Array.from(cache.keys()),
        scopes: Object.keys(SCOPES),
        sources: {
          airQuality: 'https://air-quality-api.open-meteo.com/v1/air-quality',
          weather: 'https://api.open-meteo.com/v1/forecast',
          firms: FIRMS_FEEDS.map(f => ({ id: f.id, label: f.label })),
        },
        now: new Date().toISOString(),
      });
      return;
    }

    if (pathname === '/api/aqi') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const om = await fetchOpenMeteoBundle(scope, force);
      const { hchoDailyRecords: _hchoDailyRecords, dailyPrecip: _dailyPrecip, ...rest } = om;
      sendJson(res, 200, rest);
      return;
    }

    if (pathname === '/api/wind') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const om = await fetchOpenMeteoBundle(scope, force);
      sendJson(res, 200, {
        scope: om.scope,
        scopeLabel: om.scopeLabel,
        bounds: om.bounds,
        fetchedAt: om.fetchedAt,
        dataTimeWx: om.dataTimeWx,
        wind: om.wind,
        cacheHit: om.cacheHit,
      });
      return;
    }

    if (pathname === '/api/fires-hcho') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const payload = await getFiresAndHcho(scope, force);
      sendJson(res, 200, payload);
      return;
    }

    if (pathname === '/api/cities') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const payload = await getCitiesSnapshot(force);
      sendJson(res, 200, payload);
      return;
    }

    if (pathname === '/api/satellite') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const sc = SCOPES[scope] || SCOPES.punjab;
      const cacheKey = `s5p:${sc.id}`;
      const hit = getCached(cacheKey, force);
      if (hit) {
        sendJson(res, 200, { ...hit.data, cacheHit: true });
        return;
      }
      const satData = await fetchSentinel5POverpasses(sc.bounds);
      setCached(cacheKey, satData);
      sendJson(res, 200, { ...satData, scope: sc.id, scopeLabel: sc.label, cacheHit: false });
      return;
    }

    if (pathname === '/api/ground-stations/upload') {
      if (req.method === 'POST') {
        let parsed = {};
        if (req.body && typeof req.body === 'object') {
          parsed = req.body;
        } else {
          let body = '';
          for await (const chunk of req) {
            body += chunk;
            if (body.length > 2 * 1024 * 1024) break;
          }
          try {
            parsed = JSON.parse(body || '{}');
          } catch {
            sendJson(res, 400, { error: 'Invalid JSON request body.' });
            return;
          }
        }
        const stations = parseCpcbCsvText(parsed.csvText || '', parsed.filename || 'Uploaded CPCB CSV');
        if (!stations.length) {
          sendJson(res, 400, { error: 'No valid rows found. CSV must include lat/latitude and lon/longitude columns.' });
          return;
        }
        uploadedGroundStations = stations;
        sendJson(res, 200, { status: 'ok', count: stations.length, sample: stations.slice(0, 3) });
        return;
      }
      if (req.method === 'DELETE') {
        uploadedGroundStations = [];
        sendJson(res, 200, { status: 'cleared' });
        return;
      }
      sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
      return;
    }

    if (pathname === '/api/ground-stations') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const sc = SCOPES[scope] || SCOPES.punjab;
      const om = await fetchOpenMeteoBundle(sc.id, false);
      const { latMin, latMax, lonMin, lonMax } = sc.bounds;
      const inBounds = st => st.lat >= latMin && st.lat <= latMax && st.lon >= lonMin && st.lon <= lonMax;

      const sourcesUsed = [];
      const errors = [];
      let allStations = [];

      if (process.env.OPENAQ_API_KEY) {
        try {
          const oa = await fetchOpenAqStations(sc.bounds, process.env.OPENAQ_API_KEY);
          allStations.push(...oa);
          sourcesUsed.push({ id: 'openaq', name: 'OpenAQ v3 Physical Stations', status: 'live', count: oa.length });
        } catch (e) {
          errors.push(`OpenAQ: ${e.message}`);
        }
      }

      if (process.env.WAQI_TOKEN) {
        try {
          const wq = await fetchWaqiStations(sc.bounds, process.env.WAQI_TOKEN);
          allStations.push(...wq);
          sourcesUsed.push({ id: 'waqi', name: 'WAQI CPCB Stations', status: 'live', count: wq.length });
        } catch (e) {
          errors.push(`WAQI: ${e.message}`);
        }
      }

      const localCsv = loadLocalCpcbStations(ROOT).filter(inBounds);
      if (localCsv.length) {
        allStations.push(...localCsv);
        sourcesUsed.push({ id: 'local-cpcb', name: 'Local CPCB CSV (data/raw/cpcb/)', status: 'live', count: localCsv.length });
      }

      const uploadedInScope = uploadedGroundStations.filter(inBounds);
      if (uploadedInScope.length) {
        allStations.push(...uploadedInScope);
        sourcesUsed.push({ id: 'uploaded-cpcb', name: 'Uploaded CPCB CSV', status: 'live', count: uploadedInScope.length });
      }

      const validation = validateAgainstGrid(allStations, om.grid);
      sendJson(res, 200, {
        scope: sc.id,
        scopeLabel: sc.label,
        fetchedAt: new Date().toISOString(),
        configuredKeys: {
          openaq: Boolean(process.env.OPENAQ_API_KEY),
          waqi: Boolean(process.env.WAQI_TOKEN),
          cpcbDataGov: Boolean(process.env.CPCB_API_KEY),
        },
        uploadedTotal: uploadedGroundStations.length,
        sources: sourcesUsed,
        errors,
        ...validation,
      });
      return;
    }

    if (pathname === '/api/export') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const fmt = searchParams.get('format') === 'geojson' ? 'geojson' : 'csv';
      const om = await fetchOpenMeteoBundle(scope, false);
      const stamp = new Date().toISOString().slice(0, 10);
      if (fmt === 'geojson') {
        const body = JSON.stringify(buildExportGeoJson(om), null, 2);
        res.writeHead(200, {
          'Content-Type': 'application/geo+json; charset=utf-8',
          'Content-Disposition': `attachment; filename="skyaqi-${scope}-${stamp}.geojson"`,
          'Access-Control-Allow-Origin': '*',
        });
        res.end(body);
      } else {
        const body = buildExportCsv(om);
        res.writeHead(200, {
          'Content-Type': 'text/csv; charset=utf-8',
          'Content-Disposition': `attachment; filename="skyaqi-${scope}-${stamp}.csv"`,
          'Access-Control-Allow-Origin': '*',
        });
        res.end(body);
      }
      return;
    }

    if (pathname === '/api/overview') {
      if (req.method !== 'GET') {
        sendJson(res, 405, { error: `Method ${req.method} not allowed on ${pathname}` });
        return;
      }
      const [om, fh] = await Promise.all([
        fetchOpenMeteoBundle(scope, force),
        getFiresAndHcho(scope, force),
      ]);
      sendJson(res, 200, {
        scope: om.scope,
        scopeLabel: om.scopeLabel,
        bounds: om.bounds,
        center: om.center,
        fetchedAt: new Date().toISOString(),
        dataTimeAq: om.dataTimeAq,
        dataTimeWx: om.dataTimeWx,
        stats: om.stats,
        regionPollutants: om.regionPollutants,
        modelMetrics: om.modelMetrics,
        fireStats: fh.stats,
        correlation: fh.correlation,
        sources: [...om.sources, ...fh.sources.filter(s => s.id !== 'cams-hcho')],
        cacheHit: om.cacheHit,
        cacheAgeSec: om.cacheAgeSec,
      });
      return;
    }

    if (pathname.startsWith('/api')) {
      sendJson(res, 404, { error: `Unknown endpoint: ${pathname}` });
      return;
    }

    serveStatic(req, res, pathname);
  } catch (err) {
    console.error(`[SkyAQI API ERROR] ${pathname}:`, err);
    sendJson(res, 502, {
      error: err.message || 'Upstream live data fetch failed',
      endpoint: pathname,
      timestamp: new Date().toISOString(),
    });
  }
}

const isDirectRun = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isDirectRun && !process.env.VERCEL) {
  const server = http.createServer(handleApiRequest);
  server.listen(PORT, '0.0.0.0', () => {
    console.log(`SkyAQI Live API server running at http://localhost:${PORT}`);
    console.log(`  Endpoints: /api/health, /api/aqi, /api/wind, /api/fires-hcho, /api/cities, /api/satellite, /api/ground-stations, /api/export, /api/overview`);
  });
}
