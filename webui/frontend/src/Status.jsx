import AddchartRounded from '@mui/icons-material/AddchartRounded';
import CheckRounded from '@mui/icons-material/CheckRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import IconButton from '@mui/material/IconButton';
import Table from '@mui/material/Table';
import TableBody from '@mui/material/TableBody';
import TableCell from '@mui/material/TableCell';
import TableHead from '@mui/material/TableHead';
import TableRow from '@mui/material/TableRow';
import Typography from '@mui/material/Typography';
import { Fragment, useState } from 'react';
import Charts, { useCharts } from './Charts.jsx';
import { mono } from './theme.jsx';
import { Info, SearchField, segmented, srOnly } from './ui.jsx';
import { api, count, duration, usePoll } from './util.js';

const sampleKey = (m) => {
  const tags = Object.entries(m.labels).map(([k, v]) => `${k}="${v}"`).join(',');
  return tags ? `${m.name}{${tags}}` : m.name;
};

// Long names wrap after an underscore, not mid-word.
const breakable = (name) => name.split(/(?<=_)/).map((part, i) => <Fragment key={i}>{part}<wbr /></Fragment>);

// Histogram samples are counters too.
const isCounter = (name, type) =>
  type[name] === 'counter' || (/_(bucket|sum|count)$/.test(name) && type[name.replace(/_(bucket|sum|count)$/, '')] === 'histogram');

/** M3 linear indicator: gap between active part and track, stop dot at the end. */
function Meter({ fraction, label }) {
  const percent = Math.min(100, Math.max(0, fraction * 100));
  return (
    <Box
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(percent)}
      sx={{ display: 'flex', gap: '4px', height: 8 }}
    >
      {percent > 0 && <Box sx={{ width: `${percent}%`, minWidth: 8, borderRadius: '4px', bgcolor: 'md.primary' }} />}
      <Box
        sx={{
          flex: 1,
          position: 'relative',
          borderRadius: '4px',
          bgcolor: 'md.secondaryContainer',
          '&::after': { content: '""', position: 'absolute', right: 2, top: 2, width: 4, height: 4, borderRadius: '50%', bgcolor: 'md.primary' },
        }}
      />
    </Box>
  );
}

function Metrics({ samples, help, charts }) {
  const [filter, setFilter] = useState('');
  const needle = filter.trim().toLowerCase();
  const rows = samples.filter((m) => !needle || `${m.key} ${help[m.name] ?? ''}`.toLowerCase().includes(needle));

  return (
    <Box component="section" aria-labelledby="metrics-heading">
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 1.5, mb: 1 }}>
        <Typography id="metrics-heading" variant="h6" component="h3" sx={{ px: 0.5 }}>
          Metrics
        </Typography>
        <SearchField label="Filter metrics" value={filter} onChange={setFilter} sx={{ flex: '0 1 22rem' }} />
      </Box>
      <Box sx={{ bgcolor: 'md.surfaceContainer', borderRadius: '20px', overflow: 'hidden' }}>
        <Table size="small" sx={{ tableLayout: 'fixed', '& tr:last-of-type td': { border: 0 }, '& td': { py: 0.25, overflowWrap: 'anywhere' } }}>
          <TableHead>
            <TableRow>
              <TableCell sx={{ px: { xs: 1, sm: 2 } }}>Metric</TableCell>
              <TableCell align="right" sx={{ width: { xs: 112, sm: 160 }, px: { xs: 0.5, sm: 2 } }}>
                Value
              </TableCell>
              <TableCell sx={{ width: { xs: 44, sm: 56 }, px: { xs: 0.5, sm: 1 } }}>
                <Box component="span" sx={srOnly}>
                  Chart
                </Box>
              </TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {rows.map((m) => {
              const charted = charts.has(m.key);
              const label = charted ? `Remove chart ${m.key}` : `Chart ${m.key}`;
              return (
                <TableRow key={m.key}>
                  <TableCell sx={{ px: { xs: 1, sm: 2 } }}>
                    <Box sx={{ display: 'flex', alignItems: 'center', gap: 0.5, minHeight: 32, fontFamily: mono, fontSize: '0.8125rem' }}>
                      <Box component="span" sx={{ minWidth: 0 }}>
                        {breakable(m.name)}
                        <Box component="span" sx={{ color: 'md.onSurfaceVariant' }}>
                          {m.key.slice(m.name.length)}
                        </Box>
                      </Box>
                      {help[m.name] && <Info label={`About ${m.name}`}>{help[m.name]}</Info>}
                    </Box>
                  </TableCell>
                  <TableCell align="right" sx={{ fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap', px: { xs: 0.5, sm: 2 } }}>
                    {count(m.value)}
                  </TableCell>
                  <TableCell sx={{ px: { xs: 0.5, sm: 1 } }}>
                    <IconButton
                      size="small"
                      aria-label={label}
                      aria-pressed={charted}
                      title={label}
                      onClick={() => (charted ? charts.remove(m.key) : charts.add({ key: m.key, rate: m.rate }))}
                      sx={charted ? { '&, &:hover': { bgcolor: 'md.secondaryContainer' }, color: 'md.onSecondaryContainer' } : null}
                    >
                      {charted ? <CheckRounded sx={{ fontSize: 18 }} /> : <AddchartRounded sx={{ fontSize: 18 }} />}
                    </IconButton>
                  </TableCell>
                </TableRow>
              );
            })}
            {!rows.length && (
              <TableRow>
                <TableCell colSpan={3}>No matching metrics</TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      </Box>
    </Box>
  );
}

export default function Status({ active, data, offline }) {
  const [metrics, setMetrics] = useState({ metrics: null, help: {}, type: {} });
  const [error, setError] = useState(null);
  const charts = useCharts();

  usePoll(
    async () => {
      try {
        setMetrics(await api('/api/metrics'));
        setError(null);
      } catch (e) {
        setError(e.message);
      }
    },
    2000,
    active && !offline,
  );

  if (!active) return null;

  const health = data?.health;
  const slots = health?.slot_states ?? [];
  const samples = (metrics.metrics ?? []).map((m) => {
    const key = sampleKey(m);
    return { ...m, key, rate: isCounter(m.name, metrics.type ?? {}) };
  });
  const facts = health && [
    ['Busy slots', `${health.busy_slots} of ${health.slots}`],
    ['Queued', count(health.queued)],
    ['Live tokens', count(health.live_tokens)],
    ['Context per slot', count(health.context_length)],
    ['Idle for', health.busy ? '—' : duration(health.idle_seconds)],
    ['Vision', health.vision?.enabled ? 'On' : 'Off'],
    ['Backend', health.backend],
  ];

  return (
    <Box component="section" aria-labelledby="status-heading" sx={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
      <Typography id="status-heading" component="h2" sx={srOnly}>
        Status
      </Typography>
      {error && !offline && <Alert severity="error">{error}</Alert>}
      {health?.error && <Alert severity="error">{health.error}</Alert>}
      {health?.degraded && <Alert severity="warning">{health.degraded}</Alert>}

      {!health && (
        <Typography role="status" sx={{ px: 0.5, color: 'md.onSurfaceVariant' }}>
          {data?.engine.status === 'starting' ? 'Waiting for the engine' : 'No live status'}
        </Typography>
      )}

      {health && (
        <>
          <Box
            component="dl"
            sx={{ display: 'flex', flexWrap: 'wrap', columnGap: 4, rowGap: 1, m: 0, px: 2.5, py: 1.5, borderRadius: '20px', bgcolor: 'md.surfaceContainer' }}
          >
            {facts.map(([term, value]) => (
              <Box key={term}>
                <Typography variant="caption" component="dt" sx={{ color: 'md.onSurfaceVariant' }}>
                  {term}
                </Typography>
                <Box component="dd" sx={{ m: 0, fontWeight: 600, fontVariantNumeric: 'tabular-nums' }}>
                  {value}
                </Box>
              </Box>
            ))}
          </Box>

          <Box component="section" aria-labelledby="slots-heading">
            <Typography id="slots-heading" component="h3" sx={srOnly}>
              Slots
            </Typography>
            <Box component="ul" sx={segmented}>
              {slots.map((slot, i) => {
                const fraction = health.context_length ? slot.live_tokens / health.context_length : 0;
                return (
                  <Box component="li" key={i}>
                    <Box
                      sx={{
                        display: 'grid',
                        gridTemplateColumns: { xs: '1fr auto', sm: '64px 120px minmax(0, 1fr) 200px' },
                        alignItems: 'center',
                        columnGap: 2,
                        rowGap: 0.5,
                        px: 2.5,
                        py: 1,
                        fontVariantNumeric: 'tabular-nums',
                      }}
                    >
                      <Typography variant="subtitle2">Slot {i}</Typography>
                      <Typography sx={{ textAlign: { xs: 'right', sm: 'left' }, fontWeight: slot.request ? 700 : 400 }}>
                        {slot.request ? `Request ${slot.request}` : 'Idle'}
                      </Typography>
                      <Box sx={{ gridColumn: { xs: '1 / -1', sm: 'auto' } }}>
                        <Meter fraction={fraction} label={`Slot ${i} context used`} />
                      </Box>
                      <Typography sx={{ gridColumn: { xs: '1 / -1', sm: 'auto' }, textAlign: 'right' }}>
                        {count(slot.live_tokens)} tokens, {Math.round(fraction * 100)}%
                      </Typography>
                    </Box>
                  </Box>
                );
              })}
            </Box>
          </Box>
        </>
      )}

      {/* History outlives the engine, so the charts stay when it is down. */}
      <Charts state={charts} available={samples.map(({ key, rate }) => ({ key, rate }))} active={!offline} />

      {metrics.metrics && health && <Metrics samples={samples} help={metrics.help} charts={charts} />}
    </Box>
  );
}
