import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import FormControlLabel from '@mui/material/FormControlLabel';
import Switch from '@mui/material/Switch';
import Typography from '@mui/material/Typography';
import { useLayoutEffect, useRef, useState } from 'react';
import { mono } from './theme.jsx';
import { SearchField, srOnly } from './ui.jsx';
import { logLevel } from './util.js';

const EMPHASIS = {
  error: { bgcolor: 'md.errorContainer', color: 'md.onErrorContainer', fontWeight: 700 },
  warning: { bgcolor: 'md.warningContainer', color: 'md.onWarningContainer' },
};

export default function Logs({ lines, error }) {
  const [filter, setFilter] = useState('');
  // Lines frozen at the moment of pausing; null while following the tail.
  const [paused, setPaused] = useState(null);
  const box = useRef(null);
  const lastTop = useRef(0);
  const follow = paused === null;

  const source = paused ?? lines;
  const needle = filter.trim().toLowerCase();
  const shown = source?.filter((line) => !needle || line.toLowerCase().includes(needle));

  useLayoutEffect(() => {
    const el = box.current;
    if (!follow || !el) return undefined;
    const toTail = () => (el.scrollTop = el.scrollHeight);
    toTail();
    // The box also shrinks, e.g. when a failure message appears above it.
    const observer = new ResizeObserver(toTail);
    observer.observe(el);
    return () => observer.disconnect();
  }, [follow, lines, filter]);

  // Scrolling up pauses; returning to the bottom resumes.
  function onScroll() {
    const el = box.current;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 8;
    if (follow && !atBottom && el.scrollTop < lastTop.current) setPaused(lines);
    else if (!follow && atBottom && el.scrollTop > lastTop.current) setPaused(null);
    lastTop.current = el.scrollTop;
  }

  return (
    <section aria-labelledby="logs-heading" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
      <Typography id="logs-heading" component="h2" sx={srOnly}>
        Logs
      </Typography>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'flex-end', columnGap: 2, rowGap: 1, mb: 1.5 }}>
        <SearchField label="Filter lines" value={filter} onChange={setFilter} sx={{ flex: '1 1 8rem', minWidth: 0 }} />
        {needle && shown && (
          <Typography role="status" sx={{ color: 'md.onSurfaceVariant', fontVariantNumeric: 'tabular-nums' }}>
            {shown.length} of {source.length}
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
          borderRadius: '20px',
          bgcolor: 'md.surfaceContainer',
          fontFamily: mono,
          fontSize: '0.75rem',
          lineHeight: 1.7,
          '&:focus-visible': { outline: 2, outlineStyle: 'solid', outlineColor: 'md.primary' },
        }}
      >
        {shown?.map((line, i) => (
          <Box
            key={i}
            sx={{ px: 2, whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', pl: '4em', textIndent: '-2em', ...EMPHASIS[logLevel(line)] }}
          >
            {line}
          </Box>
        ))}
        {!shown?.length && (
          <Typography sx={{ px: 2, color: 'md.onSurfaceVariant' }}>
            {!source ? 'Loading…' : needle ? 'No matching lines' : 'No output'}
          </Typography>
        )}
      </Box>
    </section>
  );
}
