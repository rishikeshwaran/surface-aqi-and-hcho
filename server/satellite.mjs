// Live ESA/Copernicus Sentinel-5P TROPOMI L2 Overpass Discovery (no API key required)
// + Verified NASA GIBS Satellite L2/L3 Raster Tile Layers

const S5P_PRODUCTS = [
  { code: 'L2__HCHO__', variable: 'HCHO (Formaldehyde)', purpose: 'VOC & biomass-burning hotspot detection' },
  { code: 'L2__NO2___', variable: 'NO₂ (Nitrogen Dioxide)', purpose: 'Urban/industrial & combustion plume tracking' },
  { code: 'L2__CO____', variable: 'CO (Carbon Monoxide)', purpose: 'Long-range biomass smoke transport' },
  { code: 'L2__SO2___', variable: 'SO₂ (Sulphur Dioxide)', purpose: 'Power plant & industrial emission plumes' },
  { code: 'L2__O3____', variable: 'O₃ (Ozone)', purpose: 'Photochemical secondary pollution' },
];

export function getGibsLayers() {
  // NRT GIBS daily tiles are reliably populated 2 days prior in UTC
  const dateStr = new Date(Date.now() - 86400000 * 2).toISOString().slice(0, 10);
  return [
    {
      id: 'modis-aod',
      label: 'MODIS AOD (NASA GIBS)',
      date: dateStr,
      maxNativeZoom: 6,
      url: `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Combined_Value_Added_AOD/default/${dateStr}/GoogleMapsCompatible_Level6/{z}/{y}/{x}.png`,
      attribution: 'NASA EOSDIS GIBS · MODIS Combined AOD',
    },
    {
      id: 'omi-so2',
      label: 'OMI SO₂ PBL (NASA GIBS)',
      date: dateStr,
      maxNativeZoom: 6,
      url: `https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/OMI_SO2_Planetary_Boundary_Layer/default/${dateStr}/GoogleMapsCompatible_Level6/{z}/{y}/{x}.png`,
      attribution: 'NASA EOSDIS GIBS · Aura OMI SO₂',
    },
  ];
}

function formatIST(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-IN', {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    hour12: true,
    timeZone: 'Asia/Kolkata',
  });
}

export async function fetchSentinel5POverpasses(bounds) {
  const { latMin, latMax, lonMin, lonMax } = bounds;
  const poly = `SRID=4326;POLYGON((${lonMin} ${latMin},${lonMax} ${latMin},${lonMax} ${latMax},${lonMin} ${latMax},${lonMin} ${latMin}))`;
  const base = 'https://catalogue.dataspace.copernicus.eu/odata/v1/Products';

  const results = await Promise.allSettled(
    S5P_PRODUCTS.map(async prod => {
      const filter =
        `Collection/Name eq 'SENTINEL-5P' and contains(Name,'${prod.code}')` +
        ` and OData.CSC.Intersects(area=geography'${poly}')`;
      const url = `${base}?$filter=${encodeURIComponent(filter)}&$orderby=${encodeURIComponent('ContentDate/Start desc')}&$top=2`;
      const res = await fetch(url, {
        headers: { 'User-Agent': 'SkyAQI-Live/1.0', Accept: 'application/json' },
        signal: AbortSignal.timeout(15000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = await res.json();
      const items = (json.value || []).map(v => ({
        id: v.Id,
        name: v.Name,
        startUtc: v.ContentDate?.Start || '',
        endUtc: v.ContentDate?.End || '',
        startIst: formatIST(v.ContentDate?.Start),
        footprint: v.GeoFootprint?.coordinates?.[0] || null,
      }));
      return { ...prod, status: 'live', passes: items };
    })
  );

  const products = results.map((r, i) => {
    if (r.status === 'fulfilled') return r.value;
    return { ...S5P_PRODUCTS[i], status: 'error', error: r.reason?.message || 'Fetch failed', passes: [] };
  });

  return {
    provider: 'ESA / Copernicus Data Space Ecosystem (Sentinel-5P TROPOMI NRTI L2)',
    fetchedAt: new Date().toISOString(),
    gibsLayers: getGibsLayers(),
    products,
  };
}
