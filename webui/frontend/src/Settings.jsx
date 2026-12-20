import ArrowDropDownRounded from '@mui/icons-material/ArrowDropDownRounded';
import FolderOutlined from '@mui/icons-material/FolderOutlined';
import LockOutlined from '@mui/icons-material/LockOutlined';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import SearchOffRounded from '@mui/icons-material/SearchOffRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import UndoRounded from '@mui/icons-material/UndoRounded';
import VisibilityOffRounded from '@mui/icons-material/VisibilityOffRounded';
import VisibilityRounded from '@mui/icons-material/VisibilityRounded';
import Alert from '@mui/material/Alert';
import Autocomplete from '@mui/material/Autocomplete';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import ButtonBase from '@mui/material/ButtonBase';
import Checkbox from '@mui/material/Checkbox';
import Divider from '@mui/material/Divider';
import IconButton from '@mui/material/IconButton';
import InputAdornment from '@mui/material/InputAdornment';
import MenuItem from '@mui/material/MenuItem';
import Skeleton from '@mui/material/Skeleton';
import Switch from '@mui/material/Switch';
import TextField from '@mui/material/TextField';
import ToggleButton from '@mui/material/ToggleButton';
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup';
import Typography from '@mui/material/Typography';
import { useEffect, useEffectEvent, useState } from 'react';
import { createPortal } from 'react-dom';
import { mono } from './theme.jsx';
import { PermissionsAlert, PermissionsDialog } from './PermissionsHelp.jsx';
import { Empty, Info, SearchField, srOnly } from './ui.jsx';
import { api, count, missingFiles, profileUrl } from './util.js';

const isNumber = (option) => option.kind === 'int' || option.kind === 'number';
const range = (option) => option.lo != null && option.hi != null && `${count(option.lo)} – ${count(option.hi)}`;

const VOCAB_BLOCKS = [
  { id: 'en', label: 'English / code (base)' },
  { id: 'eu', label: 'European' },
  { id: 'ru', label: 'Cyrillic' },
  { id: 'zh', label: 'Chinese' },
  { id: 'ja', label: 'Japanese' },
  { id: 'ko', label: 'Korean' },
  { id: 'ar', label: 'Arabic / Persian' },
  { id: 'other', label: 'Other scripts' },
];
const VOCAB_ORDER = new Map(VOCAB_BLOCKS.map((b, i) => [b.id, i]));
const VOCAB_ALIASES = { cyrillic: 'ru', cn: 'zh', jp: 'ja', kr: 'ko', fa: 'ar' };

function parseVocabFilter(raw) {
  const s = (raw ?? '').trim().toLowerCase();
  if (!s || s === 'all') return ['all'];
  const picked = new Set(['en']);
  for (const part of s.split('+')) {
    const t = VOCAB_ALIASES[part.trim()] ?? part.trim();
    if (t === 'all') return ['all'];
    if (VOCAB_ORDER.has(t)) picked.add(t);
  }
  return [...picked].sort((a, b) => VOCAB_ORDER.get(a) - VOCAB_ORDER.get(b));
}

function nextVocabFilter(prev, nextArr) {
  if (!prev.includes('all') && nextArr.includes('all')) return 'all';
  const picked = new Set(nextArr.filter((t) => t !== 'all' && VOCAB_ORDER.has(t)));
  if (picked.size === 0) return 'en';
  picked.add('en');
  return [...picked].sort((a, b) => VOCAB_ORDER.get(a) - VOCAB_ORDER.get(b)).join('+');
}

function splitTopLevel(text) {
  const parts = [];
  let depth = 0;
  let inQuote = false;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuote) {
      if (ch === '"' && text[i - 1] !== '\\') inQuote = false;
      continue;
    }
    if (ch === '"') {
      inQuote = true;
    } else if (ch === '(') {
      depth++;
    } else if (ch === ')' && depth > 0) {
      depth--;
    } else if (depth === 0) {
      for (const sep of [', or ', '; ', ', ', ' or ']) {
        if (text.startsWith(sep, i)) {
          parts.push(text.slice(start, i).trim());
          i += sep.length - 1;
          start = i + 1;
          break;
        }
      }
    }
  }
  const tail = text.slice(start).trim();
  if (tail) parts.push(tail);
  return parts;
}

function parseHelpChoices(help, choices) {
  if (!help) return null;
  const colons = [];
  let depth = 0;
  let inQuote = false;
  for (let i = 0; i < help.length - 1; i++) {
    const ch = help[i];
    if (inQuote) {
      if (ch === '"' && help[i - 1] !== '\\') inQuote = false;
      continue;
    }
    if (ch === '"') inQuote = true;
    else if (ch === '(') depth++;
    else if (ch === ')' && depth > 0) depth--;
    else if (depth === 0 && ch === ':' && help[i + 1] === ' ') colons.push(i);
  }
  if (!colons.length) return null;

  const sortedChoices = choices?.length ? [...choices].sort((a, b) => b.length - a.length) : [];
  let splitAt = -1;
  for (const idx of colons) {
    const tail = help.slice(idx + 2).trimStart();
    if (sortedChoices.some((c) => tail.startsWith(c)) || tail.startsWith("'")) {
      splitAt = idx;
      break;
    }
  }
  if (splitAt < 0) splitAt = colons.at(-1);

  const intro = help.slice(0, splitAt).trim();
  const tail = help.slice(splitAt + 2).trim();
  const parts = splitTopLevel(tail);
  if (parts.length < 2) return null;

  const items = [];
  for (const part of parts) {
    if (sortedChoices.length) {
      const matched = sortedChoices.find((c) => {
        if (!part.startsWith(c)) return false;
        const next = part[c.length];
        return next == null || next === ' ' || next === '(' || next === '=';
      });
      if (!matched) return null;
      const rest = part.slice(matched.length).trim();
      let desc = '';
      if (rest.startsWith('(') && rest.endsWith(')')) desc = rest.slice(1, -1).trim();
      else if (rest.startsWith('=')) desc = rest.slice(1).trim();
      else if (rest) return null;
      if (/^both\b/i.test(desc)) return null;
      items.push({ name: matched, desc });
    } else {
      const m = part.match(/^('[^']+'[^()]*?)\s*\((.*)\)$/);
      if (!m) return null;
      items.push({ name: m[1].trim(), desc: m[2].trim() });
    }
  }

  if (items.length < 2 || (!items.some((i) => i.desc) && items.length < 3)) return null;
  if (choices?.length) items.sort((a, b) => choices.indexOf(a.name) - choices.indexOf(b.name));
  return { intro, items };
}

function OptionHelp({ option }) {
  const parsed = parseHelpChoices(option.help, option.choices);
  if (!parsed) {
    const text = option.help || '';
    const blocks = text
      .split(/\n+/)
      .flatMap((line) => (line.length > 140 ? line.split(/(?<=\.)\s+(?=[A-Z])/) : [line]))
      .map((s) => s.trim())
      .filter(Boolean);
    if (blocks.length <= 1) return text;
    return (
      <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.75, lineHeight: 1.45 }}>
        {blocks.map((block, i) => (
          <Box key={i}>{block}</Box>
        ))}
      </Box>
    );
  }
  return (
    <>
      <Box>{parsed.intro}:</Box>
      <Box component="ul" sx={{ m: '8px 0 0', p: 0, listStyle: 'none', display: 'flex', flexDirection: 'column', gap: 0.75 }}>
        {parsed.items.map((item) => (
          <Box component="li" key={item.name} sx={{ lineHeight: 1.4 }}>
            <Box
              component="span"
              sx={{
                fontFamily: mono,
                fontWeight: 700,
                color: item.name === option.default ? 'md.primary' : 'md.onSurface',
              }}
            >
              {item.name}
            </Box>
            {item.desc && `: ${item.desc}`}
          </Box>
        ))}
      </Box>
    </>
  );
}

// Early feedback only; the engine's own checker decides on save.
function problem(option, value) {
  if (value == null) return null;
  if (/[#\n]/.test(value)) return 'Values cannot contain # or line breaks.';
  if (!isNumber(option)) return null;
  const n = Number(value);
  if (!value.trim() || !Number.isFinite(n)) return 'Enter a number.';
  if (option.kind === 'int' && !Number.isInteger(n)) return 'Enter a whole number.';
  if ((option.lo != null && n < option.lo) || (option.hi != null && n > option.hi)) return `Out of range ${range(option)}.`;
  return null;
}

const MODEL_DEFAULTS = {
  mistral5: {
    temperature: '0.6',
    'top-p': '1',
    'top-k': '0',
    'min-p': '0.005',
    'chat-template': 'mistral5',
    'model-id': 'mistral-5-nano',
  },
  qwen4exp: {
    'chat-template': 'flash-next',
    'model-id': 'qwen3.8-flash-next',
  },
  qwen4moe: {
    'chat-template': 'qwen4',
    'model-id': 'qwen4-35b-a3b',
  },
};

function effectiveDefault(option, arch) {
  const overrides = arch && MODEL_DEFAULTS[arch];
  if (overrides && Object.hasOwn(overrides, option.name)) return overrides[option.name];
  return option.default;
}

function matchesDefault(option, value, def) {
  if (value == null) return true;
  if (def == null || def === '') return false;
  if (value === def) return true;
  if (isNumber(option)) {
    const a = Number(value);
    const b = Number(def);
    if (Number.isFinite(a) && Number.isFinite(b) && String(value).trim() !== '') return a === b;
  }
  return false;
}

function Option({ id, option, value, changed, paths, arch, onChange }) {
  const [reveal, setReveal] = useState(false);
  const [selectOpen, setSelectOpen] = useState(false);
  const [cleared, setCleared] = useState(false);
  const def = effectiveDefault(option, arch);
  const unset = value == null;
  const isDefault = matchesDefault(option, value, def);
  const wide = option.kind === 'path' || option.kind === 'path_or_off';
  const error = problem(option, value);
  const mark = changed && (unset ? 'resets to default' : 'changed');
  const label = mark ? `${option.name} · ${mark}` : option.name;
  const limits = isNumber(option) && range(option);

  const showReset = (!unset && !isDefault) || (cleared && !option.secret && !wide && def != null && def !== '');
  const tools = (
    <>
      {showReset && (
        <IconButton
          size="small"
          aria-label={`Reset ${option.name} to default`}
          title="Reset to default"
          onClick={() => {
            setCleared(false);
            onChange(null);
          }}
          sx={{ width: 28, height: 28 }}
        >
          <UndoRounded sx={{ fontSize: 18 }} />
        </IconButton>
      )}
      <Info label={`About ${option.name}`}>
        <OptionHelp option={option} />
        <Box sx={{ mt: 1, fontWeight: 600, overflowWrap: 'anywhere' }}>
          Default {def || 'empty'}
          {limits && `, range ${limits}`}
        </Box>
      </Info>
    </>
  );

  if (option.kind === 'onoff') {
    return (
      <Box
        sx={{
          display: 'flex',
          alignItems: 'center',
          gap: 0.5,
          height: 40,
          pl: 1.75,
          pr: 0.75,
          borderRadius: '8px',
          border: changed ? 2 : 1,
          borderColor: changed ? 'md.primary' : 'md.outline',
          '&:hover': { borderColor: changed ? 'md.primary' : 'md.onSurface' },
        }}
      >
        <Typography
          component="span"
          variant="body2"
          id={`${id}-label`}
          noWrap
          title={option.name}
          sx={{ flex: 1, minWidth: 0, fontWeight: changed ? 700 : 400, color: changed ? 'md.primary' : 'inherit' }}
        >
          {label}
        </Typography>
        {tools}
        <Switch
          checked={(value ?? option.default) === 'on'}
          onChange={(e) => onChange(e.target.checked ? 'on' : 'off')}
          slotProps={{ input: { id, role: 'switch', 'aria-labelledby': `${id}-label` } }}
          sx={{ ml: 0.5 }}
        />
      </Box>
    );
  }

  if (option.name === 'mtp-vocab-filter') {
    const selected = parseVocabFilter(value ?? option.default);
    const allSelected = selected.includes('all');
    return (
      <TextField
        select
        id={id}
        fullWidth
        label={label}
        value={selected}
        onChange={(e) => onChange(nextVocabFilter(selected, e.target.value))}
        sx={{
          '& .MuiSelect-select': {
            pr: '8px !important',
            fontFamily: mono,
            fontSize: '0.875rem',
            color: unset ? 'md.onSurfaceVariant' : 'inherit',
          },
          '& .MuiSelect-select ~ .MuiInputAdornment-root': {
            position: 'static',
            transform: 'none',
            right: 'auto',
          },
          ...(changed && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
            '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
          }),
        }}
        slotProps={{
          inputLabel: { shrink: true },
          select: {
            multiple: true,
            open: selectOpen,
            onOpen: () => setSelectOpen(true),
            onClose: () => setSelectOpen(false),
            IconComponent: () => null,
            renderValue: (vals) => {
              const text = vals.join('+');
              return unset ? `${text} (default)` : text;
            },
          },
          input: {
            notched: true,
            sx: { pr: '6px !important' },
            endAdornment: (
              <InputAdornment position="end" sx={{ ml: 0.5 }}>
                <IconButton
                  size="small"
                  aria-label={`Open ${option.name} options`}
                  tabIndex={-1}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    setSelectOpen((v) => !v);
                  }}
                  sx={{ width: 28, height: 28 }}
                >
                  <ArrowDropDownRounded
                    sx={{ fontSize: 20, transform: selectOpen ? 'rotate(180deg)' : 'none', transition: 'transform 150ms' }}
                  />
                </IconButton>
                {tools}
              </InputAdornment>
            ),
          },
        }}
      >
        <MenuItem value="all" dense>
          <Checkbox size="small" checked={allSelected} sx={{ p: 0.5, mr: 1 }} />
          <Typography variant="body2" sx={{ fontFamily: mono, fontWeight: 600, mr: 1 }}>all</Typography>
          <Typography variant="caption" color="md.onSurfaceVariant">Full vocab</Typography>
        </MenuItem>
        <Divider sx={{ my: 0.5 }} />
        {VOCAB_BLOCKS.map((b) => (
          <MenuItem key={b.id} value={b.id} dense>
            <Checkbox
              size="small"
              checked={!allSelected && selected.includes(b.id)}
              disabled={!allSelected && b.id === 'en'}
              sx={{ p: 0.5, mr: 1 }}
            />
            <Typography variant="body2" sx={{ fontFamily: mono, fontWeight: 600, minWidth: 52 }}>{b.id}</Typography>
            <Typography variant="caption" color="md.onSurfaceVariant">{b.label}</Typography>
          </MenuItem>
        ))}
      </TextField>
    );
  }

  if (option.choices?.length > 0) {
    const choices = value != null && !option.choices.includes(value) ? [...option.choices, value] : option.choices;
    return (
      <TextField
        select
        id={id}
        fullWidth
        label={label}
        value={value ?? def}
        onChange={(e) => onChange(e.target.value)}
        sx={{
          '& .MuiSelect-select': {
            pr: '8px !important',
            color: unset ? 'md.onSurfaceVariant' : 'inherit',
          },
          '& .MuiSelect-select ~ .MuiInputAdornment-root': {
            position: 'static',
            transform: 'none',
            right: 'auto',
          },
          ...(changed && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
            '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
          }),
        }}
        slotProps={{
          inputLabel: { shrink: true },
          select: {
            open: selectOpen,
            onOpen: () => setSelectOpen(true),
            onClose: () => setSelectOpen(false),
            IconComponent: () => null,
          },
          input: {
            notched: true,
            sx: { pr: '6px !important' },
            endAdornment: (
              <InputAdornment position="end" sx={{ ml: 0.5 }}>
                <IconButton
                  size="small"
                  aria-label={`Open ${option.name} options`}
                  tabIndex={-1}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    setSelectOpen((v) => !v);
                  }}
                  sx={{ width: 28, height: 28 }}
                >
                  <ArrowDropDownRounded
                    sx={{ fontSize: 20, transform: selectOpen ? 'rotate(180deg)' : 'none', transition: 'transform 150ms' }}
                  />
                </IconButton>
                {tools}
              </InputAdornment>
            ),
          },
        }}
      >
        {choices.map((c) => (
          <MenuItem key={c} value={c}>
            {c}
            {c === def ? ' (default)' : ''}
          </MenuItem>
        ))}
      </TextField>
    );
  }

  const pathOptions = wide ? (paths?.[option.name] ?? []) : [];
  if (wide && pathOptions.length > 0) {
    return (
      <Autocomplete
        id={id}
        freeSolo
        disableClearable
        openOnFocus
        options={pathOptions}
        value={value ?? ''}
        inputValue={value ?? ''}
        open={selectOpen}
        onOpen={() => setSelectOpen(true)}
        onClose={() => setSelectOpen(false)}
        onChange={(_, next) => onChange(next ?? '')}
        onInputChange={(_, next, reason) => {
          if (reason === 'input') onChange(next);
        }}
        filterOptions={(opts, state) => {
          const q = state.inputValue.trim().toLowerCase();
          if (!q || state.inputValue === (value ?? '')) return opts;
          return opts.filter((o) => o.toLowerCase().includes(q));
        }}
        renderOption={(props, opt) => (
          <Box component="li" {...props} key={opt} sx={{ fontFamily: mono, fontSize: '0.8125rem' }}>
            {opt}
          </Box>
        )}
        sx={{
          gridColumn: '1 / -1',
          '& .MuiOutlinedInput-root.MuiAutocomplete-inputRoot': { py: 0, pl: 0, pr: '6px !important' },
          '& .MuiOutlinedInput-root.MuiAutocomplete-inputRoot .MuiAutocomplete-input': { py: '8.5px', px: '14px' },
          ...(changed && !error && {
            '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
            '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
            '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
          }),
        }}
        renderInput={(params) => (
          <TextField
            {...params}
            fullWidth
            label={label}
            placeholder={option.default}
            error={Boolean(error)}
            helperText={error || undefined}
            autoComplete="off"
            slotProps={{
              inputLabel: { ...params.slotProps?.inputLabel, shrink: true },
              htmlInput: {
                ...params.slotProps?.htmlInput,
                spellCheck: false,
                style: { fontFamily: mono, fontSize: '0.8125rem' },
              },
              input: {
                ...params.slotProps?.input,
                notched: true,
                endAdornment: (
                  <InputAdornment position="end" sx={{ ml: 0.5 }}>
                    <IconButton
                      size="small"
                      aria-label={`Open ${option.name} paths`}
                      tabIndex={-1}
                      onMouseDown={(e) => {
                        e.preventDefault();
                        setSelectOpen((v) => !v);
                      }}
                      sx={{ width: 28, height: 28 }}
                    >
                      <ArrowDropDownRounded
                        sx={{ fontSize: 20, transform: selectOpen ? 'rotate(180deg)' : 'none', transition: 'transform 150ms' }}
                      />
                    </IconButton>
                    {tools}
                  </InputAdornment>
                ),
              },
            }}
          />
        )}
      />
    );
  }

  const editableDefault = !option.secret && !wide && def != null && def !== '';
  const displayedValue = cleared && value == null ? '' : (value ?? (editableDefault ? def : ''));
  return (
    <TextField
      id={id}
      fullWidth
      label={label}
      type={option.secret && !reveal ? 'password' : 'text'}
      value={displayedValue}
      placeholder={editableDefault ? undefined : def}
      onChange={(e) => {
        setCleared(e.target.value === '');
        onChange(e.target.value);
      }}
      error={Boolean(error)}
      helperText={error || undefined}
      autoComplete={option.secret ? 'new-password' : 'off'}
      sx={{
        gridColumn: wide ? '1 / -1' : 'auto',
        // An invalid value shows as an error only.
        ...(changed && !error && {
          '& .MuiOutlinedInput-notchedOutline': { borderColor: (t) => t.vars.palette.md.primary, borderWidth: 2 },
          '& .MuiInputLabel-root': { color: 'md.primary', fontWeight: 700 },
          '& .MuiOutlinedInput-notchedOutline legend': { fontWeight: 700 },
        }),
      }}
      slotProps={{
        inputLabel: { shrink: true },
        htmlInput: {
          spellCheck: false,
          inputMode: !isNumber(option) || option.lo < 0 ? 'text' : option.kind === 'int' ? 'numeric' : 'decimal',
          style: wide ? { fontFamily: mono, fontSize: '0.8125rem' } : { fontVariantNumeric: 'tabular-nums' },
        },
        input: {
          notched: true,
          sx: { pr: 0.75 },
          endAdornment: (
            <InputAdornment position="end" sx={{ ml: 0.5 }}>
              {option.secret && (
                <IconButton size="small" aria-label={reveal ? 'Hide value' : 'Show value'} onClick={() => setReveal(!reveal)} sx={{ width: 28, height: 28 }}>
                  {reveal ? <VisibilityOffRounded sx={{ fontSize: 18 }} /> : <VisibilityRounded sx={{ fontSize: 18 }} />}
                </IconButton>
              )}
              {tools}
            </InputAdornment>
          ),
        },
      }}
    />
  );
}

// Doc headings carry a trailing aside, e.g. "(PLE)"; the rest of the title says it.
const shortTitle = (title) => title.replace(/\s*\([^)]*\)$/, '');

function Groups({ schema, group, changes, query, onPick }) {
  const changedIn = (g) => g.options.filter((o) => o.name in changes).length;
  return (
    <>
      <TextField
        select
        label="Group"
        value={group}
        onChange={(e) => onPick(e.target.value)}
        sx={{ display: { xs: query ? 'none' : 'flex', lg: 'none' } }}
      >
        {schema.groups.map((g, i) => (
          <MenuItem key={g.title} value={i} sx={{ whiteSpace: 'normal' }}>
            {shortTitle(g.title)}
            {changedIn(g) > 0 && ` (${changedIn(g)} changed)`}
          </MenuItem>
        ))}
      </TextField>

      <Box
        component="nav"
        aria-label="Option groups"
        sx={{ display: { xs: 'none', lg: 'flex' }, flexDirection: 'column', gap: '2px', position: 'sticky', top: 16, alignSelf: 'start' }}
      >
        {schema.groups.map((g, i) => {
          const selected = !query && i === group;
          return (
            <ButtonBase
              key={g.title}
              aria-current={selected ? 'true' : undefined}
              onClick={() => onPick(i)}
              sx={{
                justifyContent: 'space-between',
                gap: 1,
                minHeight: 40,
                px: 2,
                py: 0.75,
                borderRadius: '12px',
                textAlign: 'left',
                typography: 'button',
                color: 'md.onSurfaceVariant',
                ...(selected && { bgcolor: 'md.secondaryContainer', color: 'md.onSecondaryContainer', fontWeight: 700 }),
              }}
            >
              {shortTitle(g.title)}
              {changedIn(g) > 0 && (
                <Box
                  component="span"
                  aria-label={`${changedIn(g)} changed`}
                  sx={{ flexShrink: 0, minWidth: 22, px: 0.75, borderRadius: '11px', textAlign: 'center', bgcolor: 'md.tertiaryContainer', color: 'md.onTertiaryContainer' }}
                >
                  {changedIn(g)}
                </Box>
              )}
            </ButtonBase>
          );
        })}
      </Box>
    </>
  );
}

const HIDDEN_BY_ARCH = {
  mistral5: new Set([
    'ngram',
    'ngram-cache-rows',
    'ngram-in-ram',
    'gdn-precision',
    'rope-yarn-factor',
    'lm-head-lora',
    'lm-head-lora-scale',
    'literal-tags',
    'think-close-on-call',
  ]),
  qwen4exp: new Set(['gdp-precision']),
  qwen4moe: new Set(['gdp-precision']),
};

function Editor({ name, visible, missing, pathIssues, env, onOpenPermissions, toolbar, schema, schemaError, paths, group, setGroup, query, setQuery, engine, offline, ask, notify, refresh, onAction, onDirty }) {
  const [doc, setDoc] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [view, setView] = useState('form');
  const [changes, setChanges] = useState({});
  const [text, setText] = useState(null);
  const [saving, setSaving] = useState(false);
  const [switchingRam, setSwitchingRam] = useState(false);
  const [failure, setFailure] = useState(null);
  const [savedSince, setSavedSince] = useState(undefined);

  // Without the checker there is no schema: show the file, read only.
  const mode = schemaError ? 'raw' : view;
  const edits = mode === 'form' ? Object.keys(changes).length : Number(text !== null && text !== doc?.text);
  const dirty = edits > 0;

  const report = useEffectEvent((value) => onDirty(name, value));
  useEffect(() => report(dirty), [dirty]);

  async function load() {
    try {
      setDoc(await api(profileUrl(name)));
      setLoadError(null);
    } catch (e) {
      setLoadError(e.message);
    }
  }

  // Refresh from disk when shown, but never over unsaved edits.
  const reload = useEffectEvent(() => {
    if (!dirty) load();
  });
  useEffect(() => {
    if (visible) reload();
  }, [visible]);

  function discard() {
    setChanges({});
    setText(null);
    setFailure(null);
  }

  function edit(option, value) {
    setFailure(null);
    setSavedSince(undefined);
    const next = value === '' ? null : value;
    const original = doc.values[option.name] ?? null;
    const same =
      next === original ||
      (original === null && (option.kind === 'onoff' || option.choices?.length > 0 || option.name === 'mtp-vocab-filter') && next === option.default);
    setChanges((current) => {
      const { [option.name]: _, ...rest } = current;
      return same ? rest : { ...rest, [option.name]: next };
    });
  }

  async function save() {
    setSaving(true);
    setFailure(null);
    const body =
      mode === 'form'
        ? { version: doc.version, set: Object.fromEntries(Object.entries(changes).map(([k, v]) => [k, v?.trim() || null])) }
        : { version: doc.version, text };
    try {
      setDoc(await api(profileUrl(name), { method: 'PUT', body }));
      discard();
      if (engine.profile === name && ['running', 'starting'].includes(engine.status)) setSavedSince(engine.since);
      else notify(`Saved ${name}`);
      refresh();
    } catch (e) {
      setFailure({ message: e.message, conflict: e.status === 409 });
    }
    setSaving(false);
  }

  async function switchPromptCacheToRam() {
    if (!doc) return;
    setSwitchingRam(true);
    setFailure(null);
    try {
      const next = await api(profileUrl(name), {
        method: 'PUT',
        body: { version: doc.version, set: { 'prompt-cache': 'ram' } },
      });
      setDoc(next);
      setChanges((cur) => {
        const { 'prompt-cache': _, ...rest } = cur;
        return rest;
      });
      if (text !== null) setText(next.text);
      if (engine.profile === name && ['running', 'starting'].includes(engine.status)) setSavedSince(engine.since);
      notify(`Switched ${name} prompt-cache to ram`);
      refresh();
    } catch (e) {
      setFailure({ message: e.message, conflict: e.status === 409 });
    }
    setSwitchingRam(false);
  }

  const switchMode = (next) => {
    if (!next || next === mode) return;
    const go = () => {
      discard();
      setView(next);
    };
    if (!dirty) return go();
    ask({
      title: 'Discard unsaved changes?',
      body: 'Your unsaved edits will be lost.',
      confirm: 'Discard',
      danger: true,
      onConfirm: go,
    });
  };

  // Offer a restart only while the engine process that predates the save is still the one running.
  const offerRestart =
    !dirty &&
    savedSince !== undefined &&
    savedSince === engine.since &&
    engine.profile === name &&
    !['starting', 'stopping'].includes(engine.status);

  if (!doc || (!schema && !schemaError)) {
    return (
      <Box hidden={!visible}>
        {loadError ? <Alert severity="error">{loadError}</Alert> : <Skeleton variant="rounded" height={360} />}
      </Box>
    );
  }

  const needle = query.trim().toLowerCase();
  const activeWeights = 'weights' in changes ? changes.weights : doc.values.weights;
  const activeArch = (activeWeights && paths?.weights_arch?.[activeWeights]) || '';
  const hiddenOpts = HIDDEN_BY_ARCH[activeArch];
  const visibleGroups = !schema
    ? []
    : hiddenOpts
      ? schema.groups
          .map((g) => ({ ...g, options: g.options.filter((o) => !hiddenOpts.has(o.name)) }))
          .filter((g) => g.options.length)
      : schema.groups;
  const visibleSchema = schema ? { ...schema, groups: visibleGroups } : schema;
  const effGroup = group < visibleGroups.length ? group : 0;
  const sections = !visibleSchema
    ? []
    : needle
      ? visibleGroups
          .map((g) => ({ ...g, options: g.options.filter((o) => `${o.name} ${o.help}`.toLowerCase().includes(needle)) }))
          .filter((g) => g.options.length)
      : [visibleGroups[effGroup]].filter(Boolean);

  return (
    <Box sx={{ display: visible ? 'flex' : 'none', flexDirection: 'column', flex: 1 }}>
      {schemaError && (
        <Alert severity="warning" sx={{ mb: 1.5 }}>
          {schemaError} Read only.
        </Alert>
      )}
      {loadError && (
        <Alert severity="error" sx={{ mb: 1.5 }}>
          {loadError}
        </Alert>
      )}
      <PermissionsAlert
        env={env}
        weightsPath={changes.weights ?? doc?.values?.weights}
        cacheDir={changes['prompt-cache-dir'] ?? doc?.values?.['prompt-cache-dir']}
        promptCache={changes['prompt-cache'] ?? doc?.values?.['prompt-cache']}
        issues={pathIssues || []}
        onOpenHelp={onOpenPermissions}
        onSwitchRamCache={switchPromptCacheToRam}
        switchingRam={switchingRam}
      />

      {visible &&
        toolbar &&
        !schemaError &&
        createPortal(
          <>
            {mode === 'form' ? (
              <SearchField label="Search options" value={query} onChange={setQuery} sx={{ flex: { xs: '1 1 100%', sm: '1 1 14rem' }, order: { xs: 1, sm: 0 } }} />
            ) : (
              <Box sx={{ flex: '1 1 0', display: { xs: 'none', sm: 'block' } }} />
            )}
            <ToggleButtonGroup exclusive value={mode} onChange={(_, next) => switchMode(next)} aria-label="Editor">
              <ToggleButton value="form">Form</ToggleButton>
              <ToggleButton value="raw">Raw text</ToggleButton>
            </ToggleButtonGroup>
          </>,
          toolbar,
        )}

      {mode === 'raw' ? (
        <Box
          component="textarea"
          aria-label={`${name}.conf`}
          value={text ?? doc.text}
          readOnly={Boolean(schemaError)}
          spellCheck={false}
          onChange={(e) => {
            setText(e.target.value);
            setFailure(null);
            setSavedSince(undefined);
          }}
          sx={{
            width: '100%',
            flex: '1 1 0',
            minHeight: 160,
            resize: 'none',
            p: 2.5,
            border: 0,
            borderRadius: '16px',
            bgcolor: 'md.surfaceContainer',
            color: 'md.onSurface',
            fontFamily: mono,
            fontSize: '0.8125rem',
            lineHeight: 1.6,
            '&:focus-visible': { outline: 2, outlineStyle: 'solid', outlineColor: 'md.primary' },
          }}
        />
      ) : (
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'minmax(0, 1fr)', lg: '248px minmax(0, 1fr)' }, gap: 2 }}>
          <Groups
            schema={visibleSchema}
            group={effGroup}
            changes={changes}
            query={needle}
            onPick={(i) => {
              setQuery('');
              setGroup(i);
            }}
          />
          <Box sx={{ minWidth: 0 }}>
            {!sections.length && <Empty icon={SearchOffRounded} title="No matching options" />}
            {sections.map((section) => (
              <Box component="section" key={section.title} aria-label={section.title} sx={{ '& + &': { mt: 2 } }}>
                {/* Without a search the group picker already names the section. */}
                {needle && (
                  <Typography variant="h6" component="h3" sx={{ mb: 1, px: 0.5 }}>
                    {shortTitle(section.title)}
                  </Typography>
                )}
                <Box
                  sx={{
                    display: 'grid',
                    gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'repeat(2, minmax(0, 1fr))' },
                    alignItems: 'start',
                    columnGap: 1.5,
                    rowGap: 2,
                    p: { xs: 1.5, sm: 2 },
                    pt: { xs: 2, sm: 2.5 },
                    borderRadius: '16px',
                    bgcolor: 'md.surfaceContainer',
                  }}
                >
                  {section.options.map((option) => {
                    const changed = option.name in changes;
                    return (
                      <Option
                        key={option.name}
                        id={`${name}--${option.name}`}
                        option={option}
                        changed={changed}
                        paths={paths}
                        arch={activeArch}
                        value={changed ? changes[option.name] : doc.values[option.name]}
                        onChange={(value) => edit(option, value)}
                      />
                    );
                  })}
                </Box>
              </Box>
            ))}
          </Box>
        </Box>
      )}

      {(dirty || failure || offerRestart) && (
        <Box sx={{ position: mode === 'raw' ? 'static' : 'sticky', bottom: { xs: 'calc(76px + env(safe-area-inset-bottom))', sm: 16 }, zIndex: 2, mt: 2 }}>
          <Box
            sx={{
              maxWidth: 720,
              mx: 'auto',
              p: 1.5,
              borderRadius: '16px',
              bgcolor: 'md.surfaceContainerHighest',
              boxShadow: '0 4px 8px 3px rgb(0 0 0 / .12), 0 1px 3px rgb(0 0 0 / .2)',
            }}
          >
            {failure && (
              <Alert
                severity="error"
                sx={{ mb: 1, '& .MuiAlert-message': { maxHeight: 160, overflow: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere' } }}
              >
                {failure.message}
                {failure.conflict && (
                  <Box>
                    <Button
                      size="small"
                      variant="outlined"
                      sx={{ mt: 1 }}
                      onClick={() => {
                        discard();
                        load();
                      }}
                    >
                      Discard my edits and reload
                    </Button>
                  </Box>
                )}
              </Alert>
            )}
            <Box role="status" sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'flex-end', gap: 1 }}>
              {/* Narrow enough that Discard and Save stay on this row on a phone. */}
              <Typography variant="subtitle2" sx={{ flex: '1 1 7rem', px: 1 }}>
                {offerRestart
                  ? missing.length
                    ? `Saved. ${missingFiles(missing)}`
                    : 'Saved. Restart to apply.'
                  : mode === 'raw'
                    ? 'Unsaved changes'
                    : `${edits} unsaved ${edits === 1 ? 'change' : 'changes'}`}
              </Typography>
              {offerRestart ? (
                <>
                  <Button variant="text" onClick={() => setSavedSince(undefined)}>
                    Later
                  </Button>
                  <Button
                    variant="contained"
                    startIcon={<RestartAltRounded />}
                    disabled={offline || missing.length > 0}
                    onClick={() => {
                      setSavedSince(undefined);
                      onAction('restart');
                    }}
                  >
                    Restart engine
                  </Button>
                </>
              ) : (
                <>
                  <Button variant="text" disabled={!dirty || saving} onClick={discard}>
                    Discard
                  </Button>
                  <Button variant="contained" loading={saving} disabled={!dirty || offline || Boolean(schemaError)} onClick={save}>
                    Save
                  </Button>
                </>
              )}
            </Box>
          </Box>
        </Box>
      )}
    </Box>
  );
}

export default function Settings({ active, data, offline, selected, onSelect, scanDirsCount = 0, pathsVersion = 0, onOpenSetup, ...rest }) {
  const [schema, setSchema] = useState(null);
  const [schemaError, setSchemaError] = useState(null);
  const [paths, setPaths] = useState({});
  const [group, setGroup] = useState(0);
  const [query, setQuery] = useState('');
  const [visited, setVisited] = useState([]);
  const [dirty, setDirty] = useState({});
  const [toolbar, setToolbar] = useState(null);
  const [permsOpen, setPermsOpen] = useState(false);

  const names = data?.profiles.map((p) => p.name) ?? [];
  const current = [selected, data?.engine.profile].find((n) => names.includes(n)) ?? names[0];
  const checker = data?.engine.checker_ok;

  // Editors stay mounted once opened, so edits survive switching profile or page.
  if (active && current && !visited.includes(current)) setVisited([...visited, current]);

  useEffect(() => {
    if (!active || schema) return;
    api('/api/schema').then(
      (next) => {
        setSchema(next);
        setSchemaError(null);
      },
      (e) => setSchemaError(e.message),
    );
  }, [active, schema, checker]);

  useEffect(() => {
    if (!active || offline) return;
    api('/api/paths').then(setPaths, () => {});
  }, [active, offline, pathsVersion]);

  const unsaved = names.some((n) => dirty[n]);
  useEffect(() => {
    if (!unsaved) return undefined;
    const warn = (e) => e.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [unsaved]);

  return (
    <section aria-labelledby="settings-heading" style={{ display: active ? 'flex' : 'none', flexDirection: 'column', flex: 1 }}>
      <Typography id="settings-heading" component="h2" sx={srOnly}>
        Settings
      </Typography>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5, mb: 1.5 }}>
        {current && (
          <TextField
            select
            label="Profile"
            value={current}
            onChange={(e) => onSelect(e.target.value)}
            // The closed field shows the name alone; the menu marks active and unsaved.
            slotProps={{ select: { renderValue: (name) => name } }}
            sx={{ flex: { xs: '1 1 0', md: '0 0 248px' }, minWidth: 0, '& .MuiOutlinedInput-root': { height: 48, borderRadius: '12px' } }}
          >
            {names.map((n) => (
              <MenuItem key={n} value={n}>
                {n}
                {n === data.engine.profile && ' (active)'}
                {dirty[n] && ' (unsaved)'}
              </MenuItem>
            ))}
          </TextField>
        )}
        <Box ref={setToolbar} sx={{ display: 'contents' }} />
        <Box sx={{ display: 'flex', gap: 1, ml: { md: 'auto' } }}>
          <Button
            size="small"
            variant="outlined"
            startIcon={<LockOutlined />}
            onClick={() => setPermsOpen(true)}
            sx={{ height: 40, borderRadius: '10px', textTransform: 'none' }}
          >
            Permissions help
          </Button>
          {onOpenSetup && (
            <>
              <Button
                size="small"
                variant="outlined"
                startIcon={<FolderOutlined />}
                onClick={() => onOpenSetup(1)}
                sx={{ height: 40, borderRadius: '10px', textTransform: 'none' }}
              >
                Scan folders ({scanDirsCount || 1})
              </Button>
              <Button
                size="small"
                variant="text"
                startIcon={<RestartAltRounded />}
                onClick={() => onOpenSetup(0)}
                sx={{ height: 40, borderRadius: '10px', textTransform: 'none' }}
              >
                Repeat setup
              </Button>
            </>
          )}
        </Box>
      </Box>

      {!data && <Skeleton variant="rounded" height={360} />}
      {data && !names.length && <Empty icon={TuneRounded} title="No profiles" />}

      {visited
        .filter((n) => names.includes(n))
        .map((name) => (
          <Editor
            key={name}
            {...rest}
            name={name}
            visible={active && name === current}
            missing={data.profiles.find((p) => p.name === name).missing}
            pathIssues={data.profiles.find((p) => p.name === name).path_issues}
            env={data.env}
            onOpenPermissions={() => setPermsOpen(true)}
            toolbar={toolbar}
            schema={schema}
            schemaError={schemaError}
            paths={paths}
            group={group}
            setGroup={setGroup}
            query={query}
            setQuery={setQuery}
            engine={data.engine}
            offline={offline}
            onDirty={(n, value) => setDirty((d) => ({ ...d, [n]: value }))}
          />
        ))}
      <PermissionsDialog
        open={permsOpen}
        onClose={() => setPermsOpen(false)}
        env={data?.env}
        weightsPath={data?.profiles.find((p) => p.name === current)?.weights}
        issues={data?.profiles.find((p) => p.name === current)?.path_issues}
      />
    </section>
  );
}
