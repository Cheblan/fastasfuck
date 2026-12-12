import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import SearchOffRounded from '@mui/icons-material/SearchOffRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import UndoRounded from '@mui/icons-material/UndoRounded';
import VisibilityOffRounded from '@mui/icons-material/VisibilityOffRounded';
import VisibilityRounded from '@mui/icons-material/VisibilityRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import ButtonBase from '@mui/material/ButtonBase';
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
import { Empty, Info, SearchField, srOnly } from './ui.jsx';
import { api, count, missingFiles, profileUrl } from './util.js';

const isNumber = (option) => option.kind === 'int' || option.kind === 'number';
const range = (option) => option.lo != null && option.hi != null && `${count(option.lo)} – ${count(option.hi)}`;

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

function Option({ id, option, value, changed, onChange }) {
  const [reveal, setReveal] = useState(false);
  const unset = value == null;
  const wide = option.kind === 'path' || option.kind === 'path_or_off';
  const error = problem(option, value);
  const mark = changed && (unset ? 'resets to default' : 'changed');
  const label = mark ? `${option.name} · ${mark}` : option.name;
  const limits = isNumber(option) && range(option);

  const tools = (
    <>
      {!unset && (
        <IconButton
          size="small"
          aria-label={`Reset ${option.name} to default`}
          title="Reset to default"
          onClick={() => onChange(null)}
          sx={{ width: 28, height: 28 }}
        >
          <UndoRounded sx={{ fontSize: 18 }} />
        </IconButton>
      )}
      <Info label={`About ${option.name}`}>
        {option.help}
        <Box sx={{ mt: 1, fontWeight: 600, overflowWrap: 'anywhere' }}>
          Default {option.default || 'empty'}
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
          borderColor: changed ? 'md.primary' : 'md.outlineVariant',
        }}
      >
        <Typography
          component="label"
          htmlFor={id}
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
          slotProps={{ input: { id, role: 'switch' } }}
          sx={{ ml: 0.5 }}
        />
      </Box>
    );
  }

  return (
    <TextField
      id={id}
      fullWidth
      label={label}
      type={option.secret && !reveal ? 'password' : 'text'}
      value={value ?? ''}
      placeholder={option.default}
      onChange={(e) => onChange(e.target.value)}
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
                borderRadius: '22px',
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

function Editor({ name, visible, missing, toolbar, schema, schemaError, group, setGroup, query, setQuery, engine, offline, ask, notify, refresh, onAction, onDirty }) {
  const [doc, setDoc] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [view, setView] = useState('form');
  const [changes, setChanges] = useState({});
  const [text, setText] = useState(null);
  const [saving, setSaving] = useState(false);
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
    const same = next === original || (original === null && option.kind === 'onoff' && next === option.default);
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
  const offerRestart = !dirty && savedSince !== undefined && savedSince === engine.since && engine.profile === name;

  if (!doc || (!schema && !schemaError)) {
    return (
      <Box hidden={!visible}>
        {loadError ? <Alert severity="error">{loadError}</Alert> : <Skeleton variant="rounded" height={360} />}
      </Box>
    );
  }

  const needle = query.trim().toLowerCase();
  const sections = !schema
    ? []
    : needle
      ? schema.groups
          .map((g) => ({ ...g, options: g.options.filter((o) => `${o.name} ${o.help}`.toLowerCase().includes(needle)) }))
          .filter((g) => g.options.length)
      : [schema.groups[group] ?? schema.groups[0]];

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
            borderRadius: '20px',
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
            schema={schema}
            group={group}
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
                    borderRadius: '20px',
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
              borderRadius: '28px',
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
                  <Button variant="contained" startIcon={<RestartAltRounded />} disabled={offline || missing.length > 0} onClick={() => onAction('restart')}>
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

export default function Settings({ active, data, offline, selected, onSelect, ...rest }) {
  const [schema, setSchema] = useState(null);
  const [schemaError, setSchemaError] = useState(null);
  const [group, setGroup] = useState(0);
  const [query, setQuery] = useState('');
  const [visited, setVisited] = useState([]);
  const [dirty, setDirty] = useState({});
  const [toolbar, setToolbar] = useState(null);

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
            sx={{ flex: { xs: '1 1 0', md: '0 0 248px' }, minWidth: 0, '& .MuiOutlinedInput-root': { height: 48, borderRadius: '24px' } }}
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
            toolbar={toolbar}
            schema={schema}
            schemaError={schemaError}
            group={group}
            setGroup={setGroup}
            query={query}
            setQuery={setQuery}
            engine={data.engine}
            offline={offline}
            onDirty={(n, value) => setDirty((d) => ({ ...d, [n]: value }))}
          />
        ))}
    </section>
  );
}
