import CloseRounded from '@mui/icons-material/CloseRounded';
import Alert from '@mui/material/Alert';
import Autocomplete from '@mui/material/Autocomplete';
import Box from '@mui/material/Box';
import IconButton from '@mui/material/IconButton';
import TextField from '@mui/material/TextField';
import ToggleButton from '@mui/material/ToggleButton';
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup';
import Typography from '@mui/material/Typography';
import { LineChart } from '@mui/x-charts/LineChart';
import { useEffect, useState } from 'react';
import { api, usePoll } from './util.js';

const RANGES = [
  [900, '15 m'],
  [3600, '1 h'],
  [21600, '6 h'],
];
const HEIGHT = 200;
const MAX_POINTS = 360;

// Generation and prefill differ by orders of magnitude, so each gets its own axis and chart.
const DEFAULTS = {
  generation: { title: 'Generation', unit: 'tok/s', series: [{ key: 'strix_wall_decode_tokens_per_second_60s' }] },
  prefill: { title: 'Prefill', unit: 'tok/s', series: [{ key: 'strix_agg_prefill_tokens_total', rate: true }] },
  slots: {
    title: 'Slots',
    unit: 'requests',
    series: [
      { key: 'strix_agg_active_slots', label: 'Active' },
      { key: 'strix_agg_queue_depth', label: 'Queued' },
    ],
  },
  tokens: { title: 'Live tokens', unit: 'tokens', series: [{ key: 'strix_agg_live_tokens_total' }] },
  ttft: { title: 'Time to first token', unit: 's', series: [{ key: 'strix_agg_ttft_seconds_avg_60s' }] },
  mtp: { title: 'MTP', unit: 'tokens/step', series: [{ key: 'strix_agg_mtp_tokens_per_step_60s' }] },
  cache: { title: 'Prompt cache hits', unit: '%', scale: 100, series: [{ key: 'strix_prompt_cache_hit_rate' }] },
};

/** A chart is a default's id, or {key, rate} for a metric the user added. */
export const chartId = (chart) => (typeof chart === 'string' ? chart : chart.key);

function describe(chart) {
  if (typeof chart === 'string') return DEFAULTS[chart];
  const name = chart.key.split('{')[0];
  const base = /tokens_per_second/.test(name)
    ? 'tok/s'
    : /tokens/.test(name)
      ? 'tokens'
      : /seconds/.test(name)
        ? 's'
        : /bytes/.test(name)
          ? 'GiB'
          : '';
  return {
    title: chart.key,
    unit: chart.rate ? `${base}/s` : base,
    scale: base === 'GiB' ? 2 ** -30 : 1,
    series: [chart],
  };
}

function readStored(key, fallback, valid) {
  try {
    const value = JSON.parse(localStorage.getItem(key));
    return valid(value) ? value : fallback;
  } catch {
    return fallback;
  }
}

/** useState that survives reloads. */
function useStored(key, fallback, valid) {
  const [value, setValue] = useState(() => readStored(key, fallback, valid));
  useEffect(() => localStorage.setItem(key, JSON.stringify(value)), [key, value]);
  return [value, setValue];
}

export function useCharts() {
  const [charts, setCharts] = useStored('faf.charts', Object.keys(DEFAULTS), (v) =>
    Array.isArray(v) && v.every((c) => (typeof c === 'string' ? c in DEFAULTS : typeof c?.key === 'string')),
  );
  const [range, setRange] = useStored('faf.range', 900, (v) => RANGES.some(([seconds]) => seconds === v));
  return {
    charts,
    range,
    setRange,
    has: (id) => charts.some((c) => chartId(c) === id),
    add: (chart) => setCharts((list) => [...list, chart]),
    remove: (id) => setCharts((list) => list.filter((c) => chartId(c) !== id)),
  };
}

// Counters become per-second rates; a hole in time (engine down) breaks the line.
function rows({ t, series, interval }, { series: wanted, scale = 1 }, range) {
  const out = [];
  t.forEach((time, i) => {
    const gap = i > 0 && time - t[i - 1] > 3 * interval;
    if (gap) out.push({ t: new Date((t[i - 1] + interval) * 1000), s0: null, s1: null, hole: true });
    const row = { t: new Date(time * 1000) };
    wanted.forEach(({ key, rate }, n) => {
      let value = series[key]?.[i] ?? null;
      if (rate) {
        const before = i > 0 && !gap ? series[key]?.[i - 1] : null;
        // A falling counter means the engine restarted: leave a hole.
        value = value != null && before != null && value >= before ? (value - before) / (time - t[i - 1]) : null;
      }
      row[`s${n}`] = value == null ? null : value * scale;
    });
    out.push(row);
  });
  return average(out, (range * 1000) / MAX_POINTS);
}

// Long ranges: one point per fixed time bucket (so it does not shimmer between polls), never across a hole.
function average(data, width) {
  const out = [];
  let group = [];
  const flush = () => {
    if (!group.length) return;
    const mean = (name) => {
      const values = group.map((row) => row[name]).filter((v) => v != null);
      return values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    };
    out.push({ t: group.at(-1).t, s0: mean('s0'), s1: mean('s1') });
    group = [];
  };
  for (const row of data) {
    if (group.length && (row.hole || Math.floor(row.t / width) !== Math.floor(group[0].t / width))) flush();
    if (row.hole) out.push(row);
    else group.push(row);
  }
  flush();
  return out;
}

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 });
const clock = (date, seconds) =>
  date.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: seconds ? '2-digit' : undefined });

function Chart({ spec, history, range, onRemove }) {
  const data = history ? rows(history, spec, range) : [];
  const empty = !data.some((row) => spec.series.some((_, n) => row[`s${n}`] != null));
  const end = history ? Math.max(history.now, (history.t.at(-1) ?? 0) * 1000) : 0;
  const single = spec.series.length === 1;

  return (
    <Box component="li" sx={{ bgcolor: 'md.surfaceContainer', borderRadius: '20px', p: 1, minWidth: 0 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, pl: 1 }}>
        <Typography variant="subtitle2" component="h4" noWrap title={spec.title} sx={{ flex: 1 }}>
          {spec.title}
        </Typography>
        <IconButton size="small" aria-label={`Remove chart ${spec.title}`} onClick={onRemove}>
          <CloseRounded sx={{ fontSize: 18 }} />
        </IconButton>
      </Box>
      {empty ? (
        <Box sx={{ height: HEIGHT, display: 'grid', placeItems: 'center', color: 'md.onSurfaceVariant' }}>
          {history ? 'No data' : 'Loading…'}
        </Box>
      ) : (
        <LineChart
          height={HEIGHT}
          dataset={data}
          skipAnimation
          hideLegend={single}
          grid={{ horizontal: true }}
          margin={{ top: 8, right: 16, bottom: 0, left: 0 }}
          xAxis={[
            {
              dataKey: 't',
              scaleType: 'time',
              min: new Date(end - range * 1000),
              max: new Date(end),
              tickNumber: 4,
              valueFormatter: (date, context) => clock(date, context.location !== 'tick'),
            },
          ]}
          yAxis={[{ min: 0, width: 56, label: spec.unit, valueFormatter: (v) => compact.format(v) }]}
          series={spec.series.map((s, n) => ({
            dataKey: `s${n}`,
            label: s.label ?? spec.title,
            color: `var(--mui-palette-md-chart${n + 1})`,
            area: single,
            showMark: false,
            curve: spec.unit === 'requests' ? 'stepAfter' : 'linear',
            valueFormatter: (v) => (v == null ? '—' : `${compact.format(v)} ${spec.unit}`),
          }))}
          slotProps={{ legend: { position: { vertical: 'top', horizontal: 'end' } } }}
          sx={{
            // Two classes deep, to outrank the axis component's own colours.
            '& .MuiChartsAxis-root :is(.MuiChartsAxis-line, .MuiChartsAxis-tick)': { stroke: 'var(--mui-palette-md-outlineVariant)' },
            '& .MuiChartsAxis-root :is(.MuiChartsAxis-tickLabel, .MuiChartsAxis-label)': { fill: 'var(--mui-palette-md-onSurfaceVariant)' },
            '& .MuiChartsGrid-line': { stroke: 'var(--mui-palette-md-outlineVariant)', strokeOpacity: 0.6 },
            '& .MuiLineChart-area': { fillOpacity: 0.14 },
            '& .MuiLineChart-line': { strokeWidth: 2 },
          }}
        />
      )}
    </Box>
  );
}

function Picker({ state, available }) {
  const options = [
    ...Object.entries(DEFAULTS).map(([id, spec]) => ({ id, label: spec.title, group: 'Default', chart: id })),
    ...available.map((chart) => ({ id: chart.key, label: chart.key, group: 'Metrics', chart })),
  ].filter((option) => !state.has(option.id));

  return (
    <Autocomplete
      options={options}
      value={null}
      blurOnSelect
      clearOnBlur
      groupBy={(option) => option.group}
      getOptionKey={(option) => option.id}
      onChange={(_, option) => option && state.add(option.chart)}
      noOptionsText="No metrics"
      renderInput={(params) => <TextField {...params} label="Add chart" />}
      sx={{ flex: '1 1 14rem', maxWidth: 360, '& .MuiOutlinedInput-root': { borderRadius: '24px' } }}
    />
  );
}

export default function Charts({ state, available, active }) {
  const [history, setHistory] = useState(null);
  const [error, setError] = useState(null);
  const { charts, range } = state;

  const keys = [...new Set(charts.flatMap((c) => describe(c).series.map((s) => s.key)))].slice(0, 50);
  const query = new URLSearchParams([['range', range], ...keys.map((key) => ['series', key])]).toString();

  usePoll(
    async () => {
      try {
        const next = await api(`/api/metrics/history?${query}`);
        setHistory({ ...next, now: Date.now() });
        setError(null);
      } catch (e) {
        setError(e.message);
      }
    },
    5000,
    active && keys.length > 0,
    query,
  );

  return (
    <Box component="section" aria-labelledby="charts-heading">
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5, mb: 1 }}>
        <Typography id="charts-heading" variant="h6" component="h3" sx={{ px: 0.5, mr: 'auto' }}>
          Charts
        </Typography>
        <ToggleButtonGroup exclusive value={range} onChange={(_, next) => next && state.setRange(next)} aria-label="Time range">
          {RANGES.map(([seconds, label]) => (
            <ToggleButton key={seconds} value={seconds}>
              {label}
            </ToggleButton>
          ))}
        </ToggleButtonGroup>
        <Picker state={state} available={available} />
      </Box>
      {error && (
        <Alert severity="error" sx={{ mb: 1 }}>
          {error}
        </Alert>
      )}
      <Box
        component="ul"
        sx={{ listStyle: 'none', p: 0, m: 0, display: 'grid', gap: 1.5, gridTemplateColumns: 'repeat(auto-fill, minmax(min(100%, 360px), 1fr))' }}
      >
        {charts.map((chart) => (
          <Chart key={chartId(chart)} spec={describe(chart)} history={history} range={range} onRemove={() => state.remove(chartId(chart))} />
        ))}
      </Box>
    </Box>
  );
}
