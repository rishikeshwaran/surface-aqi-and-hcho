import { useState, useCallback } from 'react';
import AQIMap from './components/AQIMap';
import FireHCHOMap from './components/FireHCHOMap';
import CitiesPanel from './components/CitiesPanel';
import Methodology from './components/Methodology';
import { useLiveAPI } from './useLiveAPI';
import { formatTimeIST } from './utils';

const TABS = [
  { id: 'aqi',    label: '🗺 Surface AQI Map' },
  { id: 'fire',   label: '🔥 Fire → HCHO Live' },
  { id: 'cities', label: '🏙 Indian Cities' },
  { id: 'method', label: '🔬 Methodology & Model' },
];

const SCOPES = [
  { id: 'punjab',     label: 'Punjab' },
  { id: 'nw-india',   label: 'NW India' },
  { id: 'tamil-nadu', label: 'Tamil Nadu' },
  { id: 'all-india',  label: 'All India' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('aqi');
  const [scope, setScope] = useState('punjab');
  const [refreshTick, setRefreshTick] = useState(0);

  const aqiApi = useLiveAPI(`/api/aqi?scope=${scope}`);
  const fireApi = useLiveAPI(`/api/fires-hcho?scope=${scope}`);
  const citiesApi = useLiveAPI('/api/cities');
  const satApi = useLiveAPI(`/api/satellite?scope=${scope}`);
  const groundApi = useLiveAPI(`/api/ground-stations?scope=${scope}`);

  const handleRefreshAll = useCallback(async () => {
    setRefreshTick(t => t + 1);
    await Promise.all([
      aqiApi.refetch(true),
      fireApi.refetch(true),
      citiesApi.refetch(true),
      satApi.refetch(true),
      groundApi.refetch(true),
    ]);
  }, [aqiApi.refetch, fireApi.refetch, citiesApi.refetch, satApi.refetch, groundApi.refetch]);

  const isRefreshing = aqiApi.refreshing || fireApi.refreshing || citiesApi.refreshing || satApi.refreshing;
  const hasError = Boolean(aqiApi.error || fireApi.error);
  const lastFetched = aqiApi.data?.fetchedAt || fireApi.data?.fetchedAt;
  const statusLabel = hasError
    ? 'OFFLINE / ERROR'
    : aqiApi.loading && !aqiApi.data
    ? 'CONNECTING...'
    : 'LIVE · CAMS + FIRMS';
  const statusColor = hasError
    ? '#ff5252'
    : aqiApi.loading && !aqiApi.data
    ? '#ffd600'
    : '#00e5cc';

  return (
    <div className="page">
      {/* Navigation */}
      <nav className="nav">
        <div className="nav-brand-group">
          <div className="nav-logo">
            <div
              className="nav-logo-dot"
              style={{ background: statusColor, boxShadow: `0 0 12px ${statusColor}` }}
            />
            SkyAQI
          </div>
          <span
            className="nav-badge"
            style={{ color: statusColor, borderColor: `${statusColor}55` }}
          >
            {statusLabel}
          </span>
        </div>

        <div className="nav-tabs">
          {TABS.map(t => (
            <button
              key={t.id}
              id={`tab-${t.id}`}
              className={`nav-tab${activeTab === t.id ? ' active' : ''}`}
              onClick={() => setActiveTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="nav-controls">
          <div className="scope-toggle" role="group" aria-label="Region scope">
            {SCOPES.map(s => (
              <button
                key={s.id}
                id={`scope-${s.id}`}
                className={`scope-btn${scope === s.id ? ' active' : ''}`}
                onClick={() => setScope(s.id)}
              >
                {s.label}
              </button>
            ))}
          </div>

          <button
            id="refresh-live-btn"
            className="refresh-btn"
            onClick={handleRefreshAll}
            disabled={isRefreshing}
            title="Fetch fresh live satellite & weather data"
          >
            <span className={isRefreshing ? 'spin' : ''}>↻</span>
            {isRefreshing ? 'Syncing' : 'Refresh'}
          </button>

          <div className="nav-timestamp">
            {lastFetched ? `IST ${formatTimeIST(lastFetched)}` : '—'}
          </div>
        </div>
      </nav>

      {/* Views */}
      <div className="animate-in" key={`${activeTab}-${scope}`}>
        {activeTab === 'aqi' && (
          <AQIMap
            api={aqiApi}
            scope={scope}
            fireStats={fireApi.data?.stats}
            groundData={groundApi.data}
          />
        )}
        {activeTab === 'fire' && (
          <FireHCHOMap
            api={fireApi}
            scope={scope}
          />
        )}
        {activeTab === 'cities' && (
          <CitiesPanel api={citiesApi} />
        )}
        {activeTab === 'method' && (
          <Methodology
            aqiData={aqiApi.data}
            fireData={fireApi.data}
            satData={satApi.data}
            groundApi={groundApi}
            refreshTick={refreshTick}
            onRefresh={handleRefreshAll}
            isRefreshing={isRefreshing}
          />
        )}
      </div>
    </div>
  );
}
