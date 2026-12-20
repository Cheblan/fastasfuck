import ArticleOutlined from '@mui/icons-material/ArticleOutlined';
import ArticleRounded from '@mui/icons-material/ArticleRounded';
import BoltRounded from '@mui/icons-material/BoltRounded';
import BrightnessAutoRounded from '@mui/icons-material/BrightnessAutoRounded';
import CloudOffRounded from '@mui/icons-material/CloudOffRounded';
import DarkModeRounded from '@mui/icons-material/DarkModeRounded';
import LightModeRounded from '@mui/icons-material/LightModeRounded';
import MonitorHeartOutlined from '@mui/icons-material/MonitorHeartOutlined';
import MonitorHeartRounded from '@mui/icons-material/MonitorHeartRounded';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import ViewInArOutlined from '@mui/icons-material/ViewInArOutlined';
import ViewInArRounded from '@mui/icons-material/ViewInArRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import ButtonBase from '@mui/material/ButtonBase';
import IconButton from '@mui/material/IconButton';
import Snackbar from '@mui/material/Snackbar';
import { useColorScheme } from '@mui/material/styles';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useEffect, useRef, useState } from 'react';
import EngineSummary from './EngineSummary.jsx';
import Logs from './Logs.jsx';
import Models from './Models.jsx';
import Settings from './Settings.jsx';
import SetupWizard from './SetupWizard.jsx';
import Status from './Status.jsx';
import { ease } from './theme.jsx';
import { ConfirmDialog, Empty } from './ui.jsx';
import { api, gib, usePoll } from './util.js';

const PAGES = [
  ['models', 'Models', ViewInArOutlined, ViewInArRounded],
  ['settings', 'Settings', TuneRounded, TuneRounded],
  ['status', 'Status', MonitorHeartOutlined, MonitorHeartRounded],
  ['logs', 'Logs', ArticleOutlined, ArticleRounded],
];

const readPage = () => PAGES.find(([id]) => id === location.hash.slice(1))?.[0] ?? 'models';

function Destinations({ page }) {
  return PAGES.map(([id, label, Icon, ActiveIcon]) => {
    const selected = id === page;
    return (
      <ButtonBase
        key={id}
        component="a"
        href={`#${id}`}
        aria-current={selected ? 'page' : undefined}
        sx={{
          flex: { xs: 1, sm: 'none' },
          flexDirection: 'column',
          gap: 0.5,
          width: { sm: '100%' },
          py: 0.75,
          borderRadius: '16px',
          typography: 'overline',
          fontWeight: selected ? 700 : 500,
          color: selected ? 'md.onSurface' : 'md.onSurfaceVariant',
          // The state layer belongs to the indicator pill, not the whole item.
          '&::after': { display: 'none' },
          '@media (hover: hover)': { '&:hover .indicator::after': { opacity: 0.08 } },
        }}
      >
        <Box
          className="indicator"
          sx={{
            position: 'relative',
            width: 56,
            height: 32,
            display: 'grid',
            placeItems: 'center',
            borderRadius: '16px',
            color: selected ? 'md.onSecondaryContainer' : 'inherit',
            '&::before': {
              content: '""',
              position: 'absolute',
              inset: 0,
              borderRadius: 'inherit',
              bgcolor: 'md.secondaryContainer',
              transform: selected ? 'none' : 'scaleX(.4)',
              opacity: selected ? 1 : 0,
              transition: `transform 250ms ${ease}, opacity 150ms`,
            },
            '&::after': { content: '""', position: 'absolute', inset: 0, borderRadius: 'inherit', bgcolor: 'currentColor', opacity: 0 },
            '& svg': { position: 'relative' },
          }}
        >
          {selected ? <ActiveIcon /> : <Icon />}
        </Box>
        {label}
      </ButtonBase>
    );
  });
}

function ThemeToggle() {
  const { mode, setMode } = useColorScheme();
  const [next, Icon] = {
    system: ['light', BrightnessAutoRounded],
    light: ['dark', LightModeRounded],
    dark: ['system', DarkModeRounded],
  }[mode ?? 'system'];
  const label = `Theme: ${mode ?? 'system'}. Switch to ${next}`;
  return (
    <Tooltip title={label}>
      <IconButton aria-label={label} onClick={() => setMode(next)}>
        <Icon />
      </IconButton>
    </Tooltip>
  );
}

function Mark({ size }) {
  return (
    <Box sx={{ width: size, height: size, display: 'grid', placeItems: 'center', borderRadius: `${size / 3}px`, bgcolor: 'md.primaryContainer', color: 'md.onPrimaryContainer' }}>
      <BoltRounded />
    </Box>
  );
}

export default function App() {
  const [page, setPage] = useState(readPage);
  const [data, setData] = useState(null);
  const [offline, setOffline] = useState(null);
  const [logs, setLogs] = useState(null);
  const [logError, setLogError] = useState(null);
  const [pending, setPending] = useState(null);
  const [selected, setSelected] = useState(null);
  const [question, setQuestion] = useState(null);
  const [toast, setToast] = useState({ open: false, message: '' });
  const [webuiConfig, setWebuiConfig] = useState(null);
  const [wizardPaths, setWizardPaths] = useState({});
  const [pathsVersion, setPathsVersion] = useState(0);
  const [setupState, setSetupState] = useState({ open: false, step: 0 });
  const autoOpenedSetup = useRef(false);
  const notify = (message) => setToast({ open: true, message });

  useEffect(() => {
    api('/api/webui/config').then(
      (cfg) => {
        setWebuiConfig(cfg);
        if (!cfg.setup_done && !autoOpenedSetup.current) {
          autoOpenedSetup.current = true;
          setSetupState({ open: true, step: 0 });
        }
      },
      () => {},
    );
  }, []);

  useEffect(() => {
    if (!setupState.open) return;
    api('/api/paths').then(setWizardPaths, () => {});
  }, [setupState.open, pathsVersion]);

  const openSetup = (step = 0) => setSetupState({ open: true, step });
  const handleConfigSaved = (next) => {
    setWebuiConfig(next);
    setPathsVersion((v) => v + 1);
  };

  useEffect(() => {
    const sync = () => {
      setPage(readPage());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', sync);
    return () => window.removeEventListener('hashchange', sync);
  }, []);

  const status = data?.engine.status;
  const go = (id) => {
    location.hash = id;
  };

  async function refresh() {
    try {
      setData(await api('/api/state'));
      setOffline(null);
    } catch (e) {
      setOffline(e.message);
    }
  }
  usePoll(refresh, status === 'starting' || status === 'stopping' ? 1000 : 2000);

  usePoll(
    async () => {
      try {
        setLogs((await api('/api/logs?tail=500')).lines);
        setLogError(null);
      } catch (e) {
        setLogError(e.message);
      }
    },
    2000,
    page === 'logs' || status === 'starting',
  );

  async function send(action, profile) {
    setPending(action);
    try {
      await api('/api/engine', { method: 'POST', body: { action, profile } });
      await refresh();
    } catch (e) {
      notify(e.message);
    }
    setPending(null);
  }

  // Anything that would cut off a serving engine asks first.
  function act(action, name) {
    const { engine, health, profiles } = data;
    const target = action === 'start' ? (name ?? engine.profile ?? profiles[0]?.name) : undefined;
    const switching = target !== undefined && target !== engine.profile;
    const serving = engine.status === 'running' || (switching && engine.status === 'starting');
    const run = () => send(action, target);
    if (!serving) return run();

    const find = (n) => profiles.find((p) => p.name === n);
    const model = find(engine.profile)?.model_id || engine.profile;
    const next = find(switching ? target : engine.profile);
    const size = next?.weights_bytes ? ` (${gib(next.weights_bytes)})` : '';
    const busy = health?.busy_slots ?? 0;
    const cut = busy ? ` ${busy} ${busy === 1 ? 'request' : 'requests'} in progress will be cut off.` : '';

    const questions = {
      stop: {
        title: 'Stop the engine?',
        body: `${model} stops serving.${cut}`,
        confirm: 'Stop engine',
        danger: true,
      },
      restart: {
        title: 'Restart the engine?',
        body: `${model} is unavailable while its weights${size} reload.${cut}`,
        confirm: 'Restart',
      },
      start: {
        title: `Switch to ${target}?`,
        body: `${model} stops and ${next?.model_id || target}${size} loads.${cut}`,
        confirm: 'Switch',
      },
    };
    setQuestion({ ...questions[action], onConfirm: run });
  }

  const lastLine = logs?.findLast((line) => line.trim());

  return (
    <Box sx={{ display: 'flex', flexDirection: { xs: 'column', sm: 'row' }, minHeight: '100dvh' }}>
      <Box
        component="header"
        sx={{
          display: { xs: 'none', sm: 'flex' },
          flexDirection: 'column',
          alignItems: 'center',
          flexShrink: 0,
          width: 96,
          height: '100dvh',
          position: 'sticky',
          top: 0,
          py: 2,
          px: 1,
        }}
      >
        <Mark size={48} />
        <Typography variant="caption" sx={{ mt: 0.5, fontWeight: 600 }}>
          fastasfuck
        </Typography>
        <Box component="nav" aria-label="Main" sx={{ display: 'flex', flexDirection: 'column', gap: 0.5, width: '100%', mt: 3, mb: 'auto' }}>
          <Destinations page={page} />
        </Box>
        <Tooltip title="Repeat setup">
          <IconButton aria-label="Repeat setup" onClick={() => openSetup(0)} sx={{ color: 'md.onSurfaceVariant', mb: 0.5 }}>
            <RestartAltRounded />
          </IconButton>
        </Tooltip>
        <ThemeToggle />
      </Box>

      <Box component="header" sx={{ display: { xs: 'flex', sm: 'none' }, alignItems: 'center', gap: 1.5, px: 2, height: 64 }}>
        <Mark size={36} />
        <Typography variant="h5" component="span" sx={{ mr: 'auto' }}>
          fastasfuck
        </Typography>
        <Tooltip title="Repeat setup">
          <IconButton aria-label="Repeat setup" onClick={() => openSetup(0)} sx={{ color: 'md.onSurfaceVariant' }}>
            <RestartAltRounded />
          </IconButton>
        </Tooltip>
        <ThemeToggle />
      </Box>

      {/* Columns all the way down, so Logs and the raw editor can fill the height that is left. */}
      <Box component="main" sx={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', px: { xs: 1.5, sm: 0 }, pr: { sm: 3 }, pl: { sm: 1 }, pt: { sm: 2 }, pb: { xs: 'calc(88px + env(safe-area-inset-bottom))', sm: 3 } }}>
        <Box sx={{ flex: 1, width: '100%', maxWidth: 1200, mx: 'auto', display: 'flex', flexDirection: 'column', gap: { xs: 2, sm: 3 } }}>
          {offline && data && <Alert severity="error">{offline} Retrying…</Alert>}

          {offline && !data ? (
            <Empty icon={CloudOffRounded} title={`${offline} Retrying…`} />
          ) : (
            <>
              <EngineSummary
                engine={data?.engine}
                profiles={data?.profiles ?? []}
                selectedProfile={data?.profiles?.some((p) => p.name === selected) ? selected : undefined}
                offline={Boolean(offline)}
                pending={pending}
                lastLine={lastLine}
                compact={page !== 'models'}
                page={page}
                onAction={act}
                onLogs={() => go('logs')}
              />
              {page === 'models' && (
                <Models
                  data={data}
                  offline={Boolean(offline)}
                  pending={pending}
                  ask={setQuestion}
                  notify={notify}
                  refresh={refresh}
                  onAction={act}
                  onEdit={(name) => {
                    setSelected(name);
                    go('settings');
                  }}
                />
              )}
              <Settings
                active={page === 'settings'}
                data={data}
                offline={Boolean(offline)}
                selected={selected}
                onSelect={setSelected}
                ask={setQuestion}
                notify={notify}
                refresh={refresh}
                onAction={act}
                scanDirsCount={webuiConfig?.scan_dirs?.length ?? 0}
                pathsVersion={pathsVersion}
                onOpenSetup={openSetup}
              />
              <Status active={page === 'status'} data={data} offline={Boolean(offline)} />
              {page === 'logs' && <Logs lines={logs} error={logError} />}
            </>
          )}
        </Box>
      </Box>

      <Box
        component="nav"
        aria-label="Main"
        sx={{
          display: { xs: 'flex', sm: 'none' },
          position: 'fixed',
          bottom: 0,
          insetInline: 0,
          zIndex: 'appBar',
          bgcolor: 'md.surfaceContainer',
          px: 1,
          pt: 0.5,
          pb: 'calc(4px + env(safe-area-inset-bottom))',
        }}
      >
        <Destinations page={page} />
      </Box>

      <ConfirmDialog request={question} onClose={() => setQuestion(null)} />
      <SetupWizard
        open={setupState.open}
        initialStep={setupState.step}
        config={webuiConfig}
        paths={wizardPaths}
        profiles={data?.profiles ?? []}
        engine={data?.engine}
        onClose={() => setSetupState((s) => ({ ...s, open: false }))}
        onSaved={handleConfigSaved}
        notify={notify}
      />
      <Snackbar
        open={toast.open}
        message={toast.message}
        autoHideDuration={6000}
        onClose={(_, reason) => reason !== 'clickaway' && setToast((t) => ({ ...t, open: false }))}
        sx={{ bottom: { xs: 96, sm: 24 } }}
      />
    </Box>
  );
}
