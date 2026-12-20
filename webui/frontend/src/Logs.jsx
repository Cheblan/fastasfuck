import ClearAllRounded from '@mui/icons-material/ClearAllRounded';
import HistoryRounded from '@mui/icons-material/HistoryRounded';
import RestoreRounded from '@mui/icons-material/RestoreRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import FormControlLabel from '@mui/material/FormControlLabel';
import MenuItem from '@mui/material/MenuItem';
import Switch from '@mui/material/Switch';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { mono } from './theme.jsx';
import { SearchField, srOnly } from './ui.jsx';
import { logLevel } from './util.js';

const EMPHASIS = {
  error: { bgcolor: 'md.errorContainer', color: 'md.onErrorContainer', fontWeight: 700 },
  warning: { bgcolor: 'md.warningContainer', color: 'md.onWarningContainer' },
};

const TS_RE = /^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})/;

function findStartups(lines) {
  if (!lines?.length) return [];
  const found = [];
  for (let i = 0; i < lines.length; i += 1) {
    if (lines[i].includes('startup: config file(s)')) {
      const m = lines[i].match(TS_RE);
      found.push({ index: i, label: m ? m[1] : `Line ${i + 1}` });
    }
  }
  return found;
}

export default function Logs({ lines, error }) {
  const [filter, setFilter] = useState('');
  // Lines frozen at the moment of pausing; null while following the tail.
  const [paused, setPaused] = useState(null);
  // Number of leading lines hidden after clicking Clear (new lines keep streaming in).
  const [clearedCount, setClearedCount] = useState(0);
  const [pendingScroll, setPendingScroll] = useState(null);
  const [selectedStart, setSelectedStart] = useState(null);
  const box = useRef(null);
  const lastTop = useRef(0);
  const follow = paused === null;

  const baseSource = paused ?? lines;
  const effectiveOffset = baseSource ? Math.min(clearedCount, baseSource.length) : 0;
  const visibleSource = baseSource ? baseSource.slice(effectiveOffset) : baseSource;
  const startups = useMemo(() => findStartups(visibleSource), [visibleSource]);
  const startupSet = useMemo(() => new Set(startups.map((s) => s.index)), [startups]);
  const needle = filter.trim().toLowerCase();
  const shown = useMemo(() => {
    if (!visibleSource) return visibleSource;
    const out = [];
    for (let i = 0; i < visibleSource.length; i += 1) {
      const line = visibleSource[i];
      if (!needle || line.toLowerCase().includes(needle)) out.push({ index: i, line });
    }
    return out;
  }, [visibleSource, needle]);

  useLayoutEffect(() => {
    const el = box.current;
    if (!el || pendingScroll == null) return;
    const target = el.querySelector(`[data-line-idx="${pendingScroll}"]`);
    if (target) target.scrollIntoView({ block: 'start' });
    setPendingScroll(null);
  }, [pendingScroll, shown]);

  useLayoutEffect(() => {
    const el = box.current;
    if (!follow || !el || pendingScroll != null) return undefined;
    const toTail = () => (el.scrollTop = el.scrollHeight);
    toTail();
    // The box also shrinks, e.g. when a failure message appears above it.
    const observer = new ResizeObserver(toTail);
    observer.observe(el);
    return () => observer.disconnect();
  }, [follow, lines, filter, clearedCount, pendingScroll]);

  // Scrolling up pauses; returning to the bottom resumes.
  function onScroll() {
    const el = box.current;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 8;
    if (follow && !atBottom && el.scrollTop < lastTop.current) setPaused(lines);
    else if (!follow && atBottom && el.scrollTop > lastTop.current) setPaused(null);
    lastTop.current = el.scrollTop;
  }

  function jumpToStartup(index) {
    if (index === '') return;
    const idx = Number(index);
    if (!Number.isInteger(idx)) return;
    if (follow) setPaused(lines ?? []);
    if (filter) setFilter('');
    setSelectedStart(idx);
    setPendingScroll(idx);
  }

  function clearView() {
    const current = paused ?? lines ?? [];
    setSelectedStart(null);
    setClearedCount(current.length);
  }

  function restoreView() {
    setClearedCount(0);
  }

  return (
    <section aria-labelledby="logs-heading" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
      <Typography id="logs-heading" component="h2" sx={srOnly}>
        Logs
      </Typography>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'flex-end', columnGap: 1.5, rowGap: 1, mb: 1.5 }}>
        <SearchField label="Filter lines" value={filter} onChange={setFilter} sx={{ flex: '1 1 8rem', minWidth: 0 }} />
        {startups.length > 0 && (
          <TextField
            select
            size="small"
            value=""
            onChange={(e) => jumpToStartup(e.target.value)}
            sx={{ minWidth: 210 }}
            slotProps={{
              select: {
                displayEmpty: true,
                renderValue: () => (
                  <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.75, color: 'md.onSurfaceVariant' }}>
                    <HistoryRounded sx={{ fontSize: 18 }} />
                    <span>Jump to start ({startups.length})</span>
                  </Box>
                ),
              },
            }}
          >
            {[...startups].reverse().map((s, revIdx) => (
              <MenuItem key={s.index} value={String(s.index)} sx={{ fontFamily: mono, fontSize: '0.8125rem' }}>
                {s.label}
                {revIdx === 0 ? ' (latest)' : ''}
              </MenuItem>
            ))}
          </TextField>
        )}
        {clearedCount > 0 ? (
          <Button size="small" variant="text" startIcon={<RestoreRounded />} onClick={restoreView}>
            Show all
          </Button>
        ) : (
          <Button
            size="small"
            variant="text"
            startIcon={<ClearAllRounded />}
            disabled={!visibleSource?.length}
            onClick={clearView}
          >
            Clear
          </Button>
        )}
        {needle && shown && visibleSource && (
          <Typography role="status" sx={{ color: 'md.onSurfaceVariant', fontVariantNumeric: 'tabular-nums' }}>
            {shown.length} of {visibleSource.length}
          </Typography>
        )}
        <FormControlLabel
          label="Follow tail"
          labelPlacement="start"
          control={<Switch checked={follow} onChange={() => setPaused(follow ? (lines ?? []) : null)} />}
          sx={{ m: 0, gap: 1.5, '& .MuiFormControlLabel-label': { typography: 'button' } }}
        />
      </Box>

      {error && (
        <Alert severity="error" sx={{ mb: 1.5 }}>
          {error}
        </Alert>
      )}

      <Box
        ref={box}
        onScroll={onScroll}
        role="log"
        aria-live="off"
        aria-label="Engine output"
        tabIndex={0}
        sx={{
          flex: '1 1 0',
          minHeight: 120,
          overflow: 'auto',
          py: 1.5,
          borderRadius: '16px',
          bgcolor: 'md.surfaceContainer',
          fontFamily: mono,
          fontSize: '0.75rem',
          lineHeight: 1.7,
          '&:focus-visible': { outline: 2, outlineStyle: 'solid', outlineColor: 'md.primary' },
        }}
      >
        {shown?.map(({ index, line }) => {
          const isStart = startupSet.has(index);
          const isSelected = selectedStart === index;
          return (
            <Box
              key={index}
              data-line-idx={index}
              sx={{
                px: 2,
                whiteSpace: 'pre-wrap',
                overflowWrap: 'anywhere',
                pl: '4em',
                textIndent: '-2em',
                ...(isStart && index > 0 && { mt: 0.75, pt: 0.5, borderTop: 1, borderColor: 'md.outlineVariant' }),
                ...EMPHASIS[logLevel(line)],
                ...(isSelected && {
                  bgcolor: 'md.primaryContainer',
                  color: 'md.onPrimaryContainer',
                  fontWeight: 700,
                  borderLeft: 3,
                  borderLeftStyle: 'solid',
                  borderLeftColor: 'md.primary',
                }),
              }}
            >
              {line}
            </Box>
          );
        })}
        {!shown?.length && (
          <Typography sx={{ px: 2, color: 'md.onSurfaceVariant' }}>
            {!visibleSource ? 'Loading…' : clearedCount > 0 && !needle ? 'Logs cleared' : needle ? 'No matching lines' : 'No output'}
          </Typography>
        )}
      </Box>
    </section>
  );
}
