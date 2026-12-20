import CloseRounded from '@mui/icons-material/CloseRounded';
import PushPinRounded from '@mui/icons-material/PushPinRounded';
import Alert from '@mui/material/Alert';
import Autocomplete from '@mui/material/Autocomplete';
import Box from '@mui/material/Box';
import ButtonBase from '@mui/material/ButtonBase';
import IconButton from '@mui/material/IconButton';
import TextField from '@mui/material/TextField';
import ToggleButton from '@mui/material/ToggleButton';
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup';
import Typography from '@mui/material/Typography';
import { ChartsReferenceLine } from '@mui/x-charts/ChartsReferenceLine';
import { LineChart } from '@mui/x-charts/LineChart';
import { useEffect, useMemo, useState } from 'react';
import { api, usePoll } from './util.js';

const RANGES = [
  [900, '15 m'],
  [3600, '1 h'],
  [21600, '6 h'],
];
const HEIGHT = 200;
const MAX_POINTS = 360;
const MAX_QUERIED = 200;

// Generation and prefill differ by orders of magnitude, so each gets its own axis and chart.
const DEFAULTS = {
  generation: { title: 'Generation', unit: 'tok/s', series: [{ key: 'faf_wall_decode_tokens_per_second_60s' }] },
  prefill: { title: 'Prefill', unit: 'tok/s', series: [{ key: 'faf_agg_prefill_tokens_total', rate: true }] },
  slots: {
    title: 'Slots',
    unit: 'requests',
    series: [
      { key: 'faf_agg_active_slots', label: 'Active' },
      { key: 'faf_agg_queue_depth', label: 'Queued' },
    ],
  },
  tokens: { title: 'Live tokens', unit: 'tokens', series: [{ key: 'faf_agg_live_tokens_total' }] },
  ttft: { title: 'Time to first token', unit: 's', series: [{ key: 'faf_agg_ttft_seconds_avg_60s' }] },
  mtp: { title: 'MTP', unit: 'tokens/step', series: [{ key: 'faf_agg_mtp_tokens_per_step_60s' }] },
  cache: { title: 'Prompt cache hits', unit: '%', scale: 100, series: [{ key: 'faf_prompt_cache_hit_rate' }] },
  mtp_acceptance: { title: 'MTP acceptance rate', unit: '%', scale: 100, series: [{ key: 'faf_agg_mtp_acceptance_rate' }] },
  mtp_tokens_rate: {
    title: 'MTP drafted vs accepted',
    unit: 'tok/s',
    series: [
      { key: 'faf_agg_mtp_drafted_tokens_total', rate: true, label: 'Drafted' },
      { key: 'faf_agg_mtp_accepted_tokens_total', rate: true, label: 'Accepted' },
    ],
  },
  arbiter_verify: {
    title: 'Arbiter verify batches vs runs',
    unit: 'ops/s',
    series: [
      { key: 'faf_arbiter_verify_batches_total', rate: true, label: 'Batches' },
      { key: 'faf_arbiter_verify_runs_total', rate: true, label: 'Runs' },
    ],
  },
  cache_memory: {
    title: 'Prompt cache size',
    unit: 'GiB',
    scale: 2 ** -30,
    series: [
      { key: 'faf_prompt_cache_ram_bytes', label: 'RAM' },
      { key: 'faf_prompt_cache_disk_bytes', label: 'Disk' },
    ],
  },
  ple_hit_rate: { title: 'PLE cache hit rate', unit: '%', scale: 100, series: [{ key: 'faf_agg_ple_cache_hit_rate' }] },
  ple_rows_rate: {
    title: 'PLE rows (cached vs read)',
    unit: 'rows/s',
    series: [
      { key: 'faf_agg_ple_rows_cached_total', rate: true, label: 'Cached' },
      { key: 'faf_agg_ple_rows_read_total', rate: true, label: 'Read' },
    ],
  },
};

const PRESETS = [
  {
    id: 'overview',
    label: 'Overview',
    charts: ['generation', 'prefill', 'slots', 'tokens', 'ttft', 'mtp', 'cache'],
  },
  {
    id: 'slots',
    label: 'Per-Slot',
    charts: [
      'group:faf_raw_decode_last_tokens_per_second',
      'group:faf_raw_prefill_last_tokens_per_second',
      'group:faf_raw_live_tokens',
      'group:faf_raw_mtp_tokens_per_step',
      'group:faf_raw_mtp_acceptance_rate',
      'group:faf_turn_last_ttft_seconds',
    ],
  },
  {
    id: 'mtp',
    label: 'MTP & Spec',
    charts: ['mtp', 'mtp_acceptance', 'group:faf_raw_mtp_tokens_per_step', 'mtp_tokens_rate', 'arbiter_verify', 'generation'],
  },
  {
    id: 'cache',
    label: 'Cache & PLE',
    charts: ['cache', 'cache_memory', 'group:faf_agg_resume_total', 'ple_hit_rate', 'group:faf_raw_ple_wait_seconds_total', 'ple_rows_rate'],
  },
];

/** A chart is a default/group id string, or {key, rate} for a single metric. */
export const chartId = (chart) => (typeof chart === 'string' ? chart : chart.key);

export const isNoisyMetric = (name) => /_bucket$/.test(name);

function inferUnitAndScale(name, rate) {
  if (/acceptance_rate|hit_rate/.test(name)) return { unit: '%', scale: 100 };
  if (/tokens_per_step/.test(name)) return { unit: 'tokens/step', scale: 1 };
  if (/tokens_per_second/.test(name)) return { unit: 'tok/s', scale: 1 };
  if (/tokens/.test(name)) return { unit: rate ? 'tok/s' : 'tokens', scale: 1 };
  if (/seconds/.test(name)) return { unit: rate ? 's/s' : 's', scale: 1 };
  if (/bytes/.test(name)) return { unit: rate ? 'GiB/s' : 'GiB', scale: 2 ** -30 };
  if (/rows/.test(name)) return { unit: rate ? 'rows/s' : 'rows', scale: 1 };
  return { unit: rate ? '/s' : '', scale: 1 };
}

function prettyName(name) {
  return name
    .replace(/^faf_(?:agg_|raw_|wall_|turn_)?/, '')
    .replace(/_total$/, '')
    .replace(/_/g, ' ');
}

function formatSeriesLabel(key, baseName) {
  const suffix = key.slice(baseName.length);
  const slotMatch = suffix.match(/slot="([^"]+)"/);
  if (slotMatch) return `Slot ${slotMatch[1]}`;
  const kv = [...suffix.matchAll(/([a-zA-Z_]\w*)="([^"]*)"/g)].map((m) => (m[1] === 'source' || m[1] === 'outcome' || m[1] === 'reason' ? m[2] : `${m[1]}=${m[2]}`));
  return kv.length ? kv.join(', ') : baseName;
}

export function metricGroup(name) {
  if (/_mtp_|_verify_|_arbiter_/.test(name)) return 'MTP & Speculation';
  if (/_ple_/.test(name)) return 'PLE / N-gram';
  if (/prompt_cache|_cache_load|_resume|prompt_tokens/.test(name)) return 'Prompt Cache';
  if (/_slots|_queue|_live_tokens|_concurrency|_requests|_turn_/.test(name)) return 'Slots & Queue';
  if (/tokens_per_second|decode_tokens|prefill_tokens/.test(name)) return 'Throughput';
  return 'Latency & Guards';
}

function sortSamples(list) {
  return [...list].sort((a, b) => a.key.localeCompare(b.key, undefined, { numeric: true }));
}

function describe(chart, available) {
  if (typeof chart === 'string' && chart in DEFAULTS) return DEFAULTS[chart];
  if (typeof chart === 'string' && chart.startsWith('group:')) {
    const baseName = chart.slice('group:'.length);
    const matching = sortSamples(available.filter((s) => s.key === baseName || s.key.startsWith(`${baseName}{`)));
    const rate = matching[0]?.rate ?? /_total$/.test(baseName);
    const { unit, scale } = inferUnitAndScale(baseName, rate);
    return {
      title: prettyName(baseName),
      unit,
      scale,
      series: matching.map((m) => ({
        key: m.key,
        rate: m.rate,
        label: formatSeriesLabel(m.key, baseName),
      })),
    };
  }
  const name = chart.key.split('{')[0];
  const { unit, scale } = inferUnitAndScale(name, chart.rate);
  return {
    title: chart.key,
    unit,
    scale,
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

function useStored(key, fallback, valid) {
  const [value, setValue] = useState(() => readStored(key, fallback, valid));
  useEffect(() => localStorage.setItem(key, JSON.stringify(value)), [key, value]);
  return [value, setValue];
}

const isValidChartList = (v) =>
  Array.isArray(v) && v.every((c) => (typeof c === 'string' ? c in DEFAULTS || c.startsWith('group:') : typeof c?.key === 'string'));

export function useCharts() {
  const [preset, setPreset] = useStored(
    'faf.charts.preset',
    'overview',
    (v) => v === 'custom' || PRESETS.some((p) => p.id === v),
  );
  const [customCharts, setCustomCharts] = useStored('faf.charts.custom', PRESETS[0].charts, isValidChartList);
  const [range, setRange] = useStored('faf.range', 900, (v) => RANGES.some(([seconds]) => seconds === v));

  const charts = preset === 'custom' ? customCharts : (PRESETS.find((p) => p.id === preset)?.charts ?? PRESETS[0].charts);

  return {
    preset,
    setPreset,
    charts,
    range,
    setRange,
    has: (id) => charts.some((c) => chartId(c) === id),
    add: (chart) => {
      const id = chartId(chart);
      if (charts.some((c) => chartId(c) === id)) return;
      setCustomCharts([...charts, chart]);
      setPreset('custom');
    },
    remove: (id) => {
      setCustomCharts(charts.filter((c) => chartId(c) !== id));
      setPreset('custom');
    },
  };
}

// Counters become per-second rates; a hole in time (engine down) breaks the line.
function rows({ t, series, interval }, { series: wanted, scale = 1 }, range) {
  const out = [];
  const count = wanted.length;
  t.forEach((time, i) => {
    const gap = i > 0 && time - t[i - 1] > 3 * interval;
    if (gap) {
      const holeRow = { t: new Date((t[i - 1] + interval) * 1000), hole: true };
      for (let n = 0; n < count; n++) holeRow[`s${n}`] = null;
      out.push(holeRow);
    }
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
  return average(out, (range * 1000) / MAX_POINTS, count);
}

// Long ranges: one point per fixed time bucket (so it does not shimmer between polls), never across a hole.
function average(data, width, seriesCount) {
  const out = [];
  let group = [];
  const flush = () => {
    if (!group.length) return;
    const merged = { t: group.at(-1).t };
    for (let n = 0; n < seriesCount; n++) {
      const name = `s${n}`;
      const values = group.map((row) => row[name]).filter((v) => v != null);
      merged[name] = values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
    }
    out.push(merged);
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

function findNearestIndex(data, targetMs, maxDistMs) {
  if (targetMs == null || !data.length) return null;
  let bestIdx = null;
  let bestDiff = Infinity;
  for (let i = 0; i < data.length; i++) {
    const row = data[i];
    if (row.hole) continue;
    const diff = Math.abs(row.t.getTime() - targetMs);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  return bestDiff <= maxDistMs ? bestIdx : null;
}

function Chart({ spec, history, range, activeTime, isPinned, onHoverTime, onTogglePin, onRemove }) {
  const [hidden, setHidden] = useState(() => new Set());
  const data = useMemo(() => (history ? rows(history, spec, range) : []), [history, spec, range]);
  const empty = !data.some((row) => spec.series.some((_, n) => row[`s${n}`] != null));
  const end = history ? Math.max(history.now, (history.t.at(-1) ?? 0) * 1000) : 0;
  const multi = spec.series.length > 1;

  const bucketMs = Math.max((range * 1000) / MAX_POINTS, (history?.interval ?? 5) * 1000) * 2.5;
  const activeIndex = useMemo(() => findNearestIndex(data, activeTime, bucketMs), [data, activeTime, bucketMs]);
  const activeRow = activeIndex != null ? data[activeIndex] : null;

  const visibleSeries = spec.series
    .map((s, n) => ({ s, n }))
    .filter(({ n }) => !hidden.has(n));
  const effectiveVisible = visibleSeries.length ? visibleSeries : spec.series.map((s, n) => ({ s, n }));
  const singleVisible = effectiveVisible.length === 1;

  const toggleSeries = (idx, e) => {
    const multiToggle = e.ctrlKey || e.metaKey || e.shiftKey;
    setHidden((prev) => {
      const total = spec.series.length;
      if (multiToggle) {
        const next = new Set(prev);
        if (next.has(idx)) next.delete(idx);
        else if (next.size < total - 1) next.add(idx);
        return next;
      }
      // Grafana isolate: click isolates this series; clicking the only visible series restores all.
      const onlyThisVisible = prev.size === total - 1 && !prev.has(idx);
      if (onlyThisVisible) return new Set();
      const next = new Set();
      for (let i = 0; i < total; i++) {
        if (i !== idx) next.add(i);
      }
      return next;
    });
  };

  const formatVal = (v) => (v == null ? '—' : `${compact.format(v)}${spec.unit ? ` ${spec.unit}` : ''}`);

  return (
    <Box
      component="li"
      onMouseLeave={() => {
        if (!isPinned) onHoverTime(null);
      }}
      sx={{ bgcolor: 'md.surfaceContainer', borderRadius: '12px', p: 1, minWidth: 0 }}
    >
      <Box sx={{ display: 'flex', alignItems: 'center', gap: 1, pl: 1 }}>
        <Typography variant="subtitle2" component="h4" noWrap title={spec.title} sx={{ flex: 1, minWidth: 0 }}>
          {spec.title}
        </Typography>
        {activeRow && (
          <Typography
            variant="caption"
            sx={{ color: isPinned ? 'md.primary' : 'md.onSurfaceVariant', fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}
          >
            {clock(activeRow.t, true)}
            {!multi && ` · ${formatVal(activeRow.s0)}`}
          </Typography>
        )}
        <IconButton size="small" aria-label={`Remove chart ${spec.title}`} onClick={onRemove}>
          <CloseRounded sx={{ fontSize: 18 }} />
        </IconButton>
      </Box>

      {multi && (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.5, px: 1, pb: 0.5 }}>
          {spec.series.map((s, n) => {
            const isHidden = hidden.has(n);
            const val = activeRow ? activeRow[`s${n}`] : null;
            return (
              <ButtonBase
                key={s.key}
                aria-pressed={!isHidden}
                title="Click to isolate, Ctrl+click to toggle"
                onClick={(e) => toggleSeries(n, e)}
                sx={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 0.5,
                  px: 0.75,
                  py: 0.25,
                  borderRadius: '8px',
                  fontSize: '0.75rem',
                  lineHeight: 1.3,
                  color: 'md.onSurfaceVariant',
                  opacity: isHidden ? 0.38 : 1,
                  textDecoration: isHidden ? 'line-through' : 'none',
                  bgcolor: isHidden ? 'transparent' : 'md.surfaceContainerHigh',
                }}
              >
                <Box
                  component="span"
                  sx={{ width: 8, height: 8, borderRadius: '50%', bgcolor: `var(--mui-palette-md-chart${(n % 8) + 1})`, flexShrink: 0 }}
                />
                <span>{s.label ?? s.key}</span>
                {activeRow && !isHidden && (
                  <Box component="span" sx={{ color: 'md.onSurface', fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                    {formatVal(val)}
                  </Box>
                )}
              </ButtonBase>
            );
          })}
        </Box>
      )}

      {empty ? (
        <Box sx={{ height: HEIGHT, display: 'grid', placeItems: 'center', color: 'md.onSurfaceVariant' }}>
          {history ? 'No data' : 'Loading…'}
        </Box>
      ) : (
        <LineChart
          height={HEIGHT}
          dataset={data}
          skipAnimation
          hideLegend
          grid={{ horizontal: true }}
          margin={{ top: 8, right: 16, bottom: 0, left: 0 }}
          axisHighlight={{ x: 'line' }}
          highlightedAxis={activeIndex != null ? [{ axisId: 'time', dataIndex: activeIndex }] : []}
          onHighlightedAxisChange={(items) => {
            if (isPinned) return;
            const idx = items?.[0]?.dataIndex;
            const row = idx != null ? data[idx] : null;
            onHoverTime(row && !row.hole ? row.t.getTime() : null);
          }}
          onAxisClick={(_, d) => {
            const idx = d?.dataIndex;
            const row = idx != null ? data[idx] : null;
            if (row && !row.hole) onTogglePin(row.t.getTime());
          }}
          xAxis={[
            {
              id: 'time',
              dataKey: 't',
              scaleType: 'time',
              min: new Date(end - range * 1000),
              max: new Date(end),
              tickNumber: 4,
              valueFormatter: (date, context) => clock(date, context.location !== 'tick'),
            },
          ]}
          yAxis={[{ min: 0, width: 56, label: spec.unit, valueFormatter: (v) => compact.format(v) }]}
          series={effectiveVisible.map(({ s, n }) => ({
            id: s.key,
            dataKey: `s${n}`,
            label: s.label ?? spec.title,
            color: `var(--mui-palette-md-chart${(n % 8) + 1})`,
            area: singleVisible,
            showMark: false,
            curve: spec.unit === 'requests' ? 'stepAfter' : 'linear',
            valueFormatter: (v) => formatVal(v),
          }))}
          sx={{
            cursor: 'crosshair',
            // Two classes deep, to outrank the axis component's own colours.
            '& .MuiChartsAxis-root :is(.MuiChartsAxis-line, .MuiChartsAxis-tick)': { stroke: 'var(--mui-palette-md-outlineVariant)' },
            '& .MuiChartsAxis-root :is(.MuiChartsAxis-tickLabel, .MuiChartsAxis-label)': { fill: 'var(--mui-palette-md-onSurfaceVariant)' },
            '& .MuiChartsGrid-line': { stroke: 'var(--mui-palette-md-outlineVariant)', strokeOpacity: 0.6 },
            '& .MuiLineChart-area': { fillOpacity: 0.14 },
            '& .MuiLineChart-line': { strokeWidth: 2 },
          }}
        >
          {isPinned && activeRow && (
            <ChartsReferenceLine
              x={activeRow.t}
              lineStyle={{ stroke: 'var(--mui-palette-md-primary)', strokeDasharray: '4 3', strokeWidth: 1.5 }}
            />
          )}
        </LineChart>
      )}
    </Box>
  );
}

function Picker({ state, available }) {
  const byBase = new Map();
  for (const item of available) {
    const base = item.key.split('{')[0];
    if (isNoisyMetric(base)) continue;
    if ((/_count$/.test(base) || /_sum$/.test(base)) && available.some((a) => a.key.split('{')[0] === base.replace(/_(count|sum)$/, '_avg'))) {
      continue;
    }
    if (!byBase.has(base)) byBase.set(base, []);
    byBase.get(base).push(item);
  }

  const metricOptions = [];
  for (const [base, items] of byBase) {
    if (items.length > 1) {
      const hasSlot = items.some((i) => i.key.includes('slot="'));
      metricOptions.push({
        id: `group:${base}`,
        label: `${prettyName(base)} (${items.length} ${hasSlot ? 'slots' : 'series'})`,
        group: metricGroup(base),
        chart: `group:${base}`,
      });
    } else {
      const m = items[0];
      metricOptions.push({
        id: m.key,
        label: `${prettyName(base)} (${m.key})`,
        group: metricGroup(base),
        chart: m,
      });
    }
  }

  const options = [
    ...Object.entries(DEFAULTS).map(([id, spec]) => ({ id, label: spec.title, group: 'Presets', chart: id })),
    ...metricOptions.sort((a, b) => a.group.localeCompare(b.group) || a.label.localeCompare(b.label)),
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
      sx={{ flex: '1 1 14rem', maxWidth: 360, '& .MuiOutlinedInput-root': { borderRadius: '12px' } }}
    />
  );
}

export default function Charts({ state, available, active }) {
  const [history, setHistory] = useState(null);
  const [error, setError] = useState(null);
  const [hoverTime, setHoverTime] = useState(null);
  const [pinnedTime, setPinnedTime] = useState(null);
  const { charts, range, preset, setPreset } = state;

  useEffect(() => {
    if (pinnedTime == null) return undefined;
    const onKey = (e) => {
      if (e.key === 'Escape') setPinnedTime(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [pinnedTime]);

  const specs = useMemo(() => charts.map((c) => ({ id: chartId(c), spec: describe(c, available) })), [charts, available]);
  const keys = [...new Set(specs.flatMap(({ spec }) => spec.series.map((s) => s.key)))].slice(0, MAX_QUERIED);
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

  const activeTime = pinnedTime ?? hoverTime;
  const togglePin = (timeMs) => {
    setPinnedTime((cur) => (cur != null && Math.abs(cur - timeMs) < 1000 ? null : timeMs));
  };

  return (
    <Box component="section" aria-labelledby="charts-heading">
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5, mb: 1 }}>
        <Typography id="charts-heading" variant="h6" component="h3" sx={{ px: 0.5 }}>
          Charts
        </Typography>
        <ToggleButtonGroup exclusive value={preset} onChange={(_, next) => next && setPreset(next)} aria-label="Chart presets">
          {PRESETS.map((p) => (
            <ToggleButton key={p.id} value={p.id}>
              {p.label}
            </ToggleButton>
          ))}
          <ToggleButton value="custom">Custom</ToggleButton>
        </ToggleButtonGroup>
        {pinnedTime != null && (
          <ButtonBase
            onClick={() => setPinnedTime(null)}
            aria-label="Clear pinned crosshair"
            title="Click or press Esc to unpin crosshair"
            sx={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 0.5,
              height: 32,
              px: 1.5,
              borderRadius: '10px',
              bgcolor: 'md.primaryContainer',
              color: 'md.onPrimaryContainer',
              typography: 'button',
              fontSize: '0.8125rem',
            }}
          >
            <PushPinRounded sx={{ fontSize: 16 }} />
            <span>Pinned {clock(new Date(pinnedTime), true)}</span>
            <CloseRounded sx={{ fontSize: 16 }} />
          </ButtonBase>
        )}
        <Box sx={{ ml: 'auto', display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5 }}>
          <ToggleButtonGroup exclusive value={range} onChange={(_, next) => next && state.setRange(next)} aria-label="Time range">
            {RANGES.map(([seconds, label]) => (
              <ToggleButton key={seconds} value={seconds}>
                {label}
              </ToggleButton>
            ))}
          </ToggleButtonGroup>
          <Picker state={state} available={available} />
        </Box>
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
        {specs.map(({ id, spec }) => (
          <Chart
            key={id}
            spec={spec}
            history={history}
            range={range}
            activeTime={activeTime}
            isPinned={pinnedTime != null}
            onHoverTime={setHoverTime}
            onTogglePin={togglePin}
            onRemove={() => state.remove(id)}
          />
        ))}
      </Box>
    </Box>
  );
}
