// Official Indian CPCB National AQI colour scale
export const AQI_SCALE = [
  { label: 'Good',         min: 0,   max: 50,  color: '#00c853', rgb: [0, 200, 83] },
  { label: 'Satisfactory', min: 51,  max: 100, color: '#aeea00', rgb: [174, 234, 0] },
  { label: 'Moderate',     min: 101, max: 200, color: '#ffd600', rgb: [255, 214, 0] },
  { label: 'Poor',         min: 201, max: 300, color: '#ff6d00', rgb: [255, 109, 0] },
  { label: 'Very Poor',    min: 301, max: 400, color: '#dd2c00', rgb: [221, 44, 0] },
  { label: 'Severe',       min: 401, max: 500, color: '#8e0000', rgb: [142, 0, 0] },
];

export function getAqiCategory(aqi) {
  const v = Number(aqi) || 0;
  if (v <= 50) return AQI_SCALE[0];
  if (v <= 100) return AQI_SCALE[1];
  if (v <= 200) return AQI_SCALE[2];
  if (v <= 300) return AQI_SCALE[3];
  if (v <= 400) return AQI_SCALE[4];
  return AQI_SCALE[5];
}

export function formatDateDisplay(dateStr) {
  if (!dateStr) return '';
  const d = new Date(dateStr + 'T00:00:00');
  return d.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' });
}

export function formatTimeIST(isoStr) {
  if (!isoStr) return '—';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr;
  return d.toLocaleTimeString('en-IN', {
    hour: '2-digit',
    minute: '2-digit',
    hour12: true,
    timeZone: 'Asia/Kolkata',
  });
}

export function formatDateTimeIST(isoStr) {
  if (!isoStr) return '—';
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return isoStr;
  return d.toLocaleString('en-IN', {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    hour12: true,
    timeZone: 'Asia/Kolkata',
  });
}

export function speedColor(speedMs) {
  const t = Math.min((Number(speedMs) || 0) / 10, 1);
  const r = Math.round(59 + t * 196);
  const g = Math.round(180 - t * 145);
  const b = Math.round(255 - t * 200);
  return `rgb(${r},${g},${b})`;
}

export function frpColor(frp) {
  const v = Number(frp) || 0;
  if (v >= 50) return '#ff1744';
  if (v >= 20) return '#ff5200';
  if (v >= 8) return '#ff9100';
  return '#ffea00';
}
