import ArticleRounded from '@mui/icons-material/ArticleRounded';
import CheckCircleRounded from '@mui/icons-material/CheckCircleRounded';
import CloudOffRounded from '@mui/icons-material/CloudOffRounded';
import ErrorRounded from '@mui/icons-material/ErrorRounded';
import HourglassTopRounded from '@mui/icons-material/HourglassTopRounded';
import LinkOffRounded from '@mui/icons-material/LinkOffRounded';
import PlayArrowRounded from '@mui/icons-material/PlayArrowRounded';
import RestartAltRounded from '@mui/icons-material/RestartAltRounded';
import SearchOffRounded from '@mui/icons-material/SearchOffRounded';
import StopCircleRounded from '@mui/icons-material/StopCircleRounded';
import StopRounded from '@mui/icons-material/StopRounded';
import UpdateRounded from '@mui/icons-material/UpdateRounded';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Skeleton from '@mui/material/Skeleton';
import Typography from '@mui/material/Typography';
import { mono } from './theme.jsx';
import { WavyProgress } from './ui.jsx';
import { duration, missingFiles } from './util.js';

// Every state has its own icon and word, so colour is never the only signal.
const STATES = {
  running: ['Running', CheckCircleRounded, 'primaryContainer', 'onPrimaryContainer', 'success'],
  starting: ['Starting', HourglassTopRounded, 'secondaryContainer', 'onSecondaryContainer', 'primary'],
  stopping: ['Stopping', HourglassTopRounded, 'secondaryContainer', 'onSecondaryContainer', 'primary'],
  stopped: ['Stopped', StopCircleRounded, 'surfaceContainerHigh', 'onSurface', 'onSurfaceVariant'],
  failed: ['Failed', ErrorRounded, 'errorContainer', 'onErrorContainer', 'error'],
  missing: ['No engine container', SearchOffRounded, 'errorContainer', 'onErrorContainer', 'error'],
  unavailable: ['Podman unavailable', LinkOffRounded, 'errorContainer', 'onErrorContainer', 'error'],
  offline: ['Disconnected', CloudOffRounded, 'surfaceContainerHigh', 'onSurface', 'onSurfaceVariant'],
};

const RUNTIME_LABEL = {
  podman: 'Podman',
  docker: 'Docker',
  systemd: 'systemd',
  'systemd-user': 'systemd',
};

// One command to run on the box (click selects all of it).
const GUIDANCE = {
  missing: 'webui/up.sh',
  unavailable: 'systemctl --user enable --now podman.socket && webui/up.sh',
};

function Pill({ icon: Icon, iconColor, children, sx }) {
  return (
    <Box
      component="span"
      sx={{
        display: 'inline-flex',
        alignItems: 'center',
        gap: 0.75,
        height: 32,
        pl: 1,
        pr: 1.5,
        borderRadius: '12px',
        bgcolor: 'md.surface',
        color: 'md.onSurface',
        typography: 'button',
        whiteSpace: 'nowrap',
        ...sx,
      }}
    >
      <Icon sx={{ fontSize: 20, color: iconColor }} />
      {children}
    </Box>
  );
}

export default function EngineSummary({ engine, profiles, selectedProfile, offline, pending, lastLine, compact, page, onAction, onLogs }) {
  if (!engine) return <Skeleton variant="rounded" height={compact ? 72 : 188} />;

  const status = offline ? 'offline' : engine.status;
  const rtLabel = RUNTIME_LABEL[engine.runtime] ?? 'Podman';
  const isSystemd = engine.runtime === 'systemd' || engine.runtime === 'systemd-user';
  const stateEntry =
    status === 'missing'
      ? [isSystemd ? 'No engine service' : 'No engine container', SearchOffRounded, 'errorContainer', 'onErrorContainer', 'error']
      : status === 'unavailable'
        ? [`${rtLabel} unavailable`, LinkOffRounded, 'errorContainer', 'onErrorContainer', 'error']
        : (STATES[status] ?? STATES.stopped);
  const [label, Icon, background, color, accent] = stateEntry;
  // When stopped on Settings, preview and start the profile being viewed rather than the last active one.
  const targetName = status === 'stopped' && page === 'settings' && selectedProfile ? selectedProfile : undefined;
  const shownName = targetName ?? engine.profile;
  const profile = profiles.find((p) => p.name === shownName);
  const loading = status === 'starting' || status === 'stopping';
  // A fatal GPU error leaves the container up (no exit code): it needs a restart, not a start.
  const containerUp = status === 'running' || status === 'starting' || (status === 'failed' && engine.exit_code == null);
  const guidance = engine.guidance || GUIDANCE[status];
  const size = compact ? 'small' : 'large';

  const elapsed = engine.since && containerUp && status !== 'failed' ? duration(Date.now() / 1000 - engine.since) : null;
  const timing = elapsed && (status === 'running' ? `Up ${elapsed}` : `Loading for ${elapsed}`);

  const headline = profile?.model_id || shownName || 'No model selected';
  const facts = [
    shownName && shownName !== headline && `Profile ${shownName}`,
    !compact && profile && `port ${profile.port}`,
    compact && timing,
  ].filter(Boolean);
  // What Start or Restart would load cannot start without these.
  const lacking = (shownName ? profile : profiles[0])?.missing ?? [];

  const button = (action, text, ButtonIcon, variant) => (
    <Button
      key={action}
      size={size}
      variant={variant}
      startIcon={<ButtonIcon />}
      loading={pending === action}
      loadingPosition="start"
      disabled={
        offline ||
        status === 'stopping' ||
        (Boolean(pending) && pending !== action) ||
        !profiles.length ||
        (action !== 'stop' && lacking.length > 0)
      }
      onClick={() => onAction(action, action === 'start' ? targetName : undefined)}
    >
      {text}
    </Button>
  );

  const actions = [];
  if (status === 'failed' && page !== 'logs') {
    actions.push(
      <Button key="logs" size={size} variant="outlined" startIcon={<ArticleRounded />} onClick={onLogs}>
        View logs
      </Button>,
    );
  }
  if (!guidance && !offline) {
    if (containerUp || status === 'stopping') {
      actions.push(button('stop', 'Stop', StopRounded, 'outlined'));
      if (status !== 'starting' && status !== 'stopping') {
        actions.push(button('restart', 'Restart', RestartAltRounded, 'contained'));
      }
    } else {
      actions.push(button('start', 'Start', PlayArrowRounded, 'contained'));
    }
  }

  const badge = (
    <Pill icon={Icon} iconColor={`md.${accent}`}>
      {label}
    </Pill>
  );
  const stale = engine.stale && !offline && (
    <Pill icon={UpdateRounded} sx={{ bgcolor: 'md.warningContainer', color: 'md.onWarningContainer' }}>
      Restart to apply
    </Pill>
  );

  return (
    <Box
      component="section"
      aria-label="Engine"
      sx={{
        bgcolor: `md.${background}`,
        color: `md.${color}`,
        borderRadius: '16px',
        p: compact ? { xs: 1.5, sm: '12px 16px' } : { xs: 2, sm: 3 },
      }}
    >
      <Box role="status" sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 1.5 }}>
        {!compact && (
          <>
            {badge}
            {timing && <span>{timing}</span>}
            {stale}
          </>
        )}
      </Box>

      <Box
        sx={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: compact ? 'center' : 'flex-end',
          gap: compact ? 1.5 : 3,
          mt: compact ? 0 : 1.5,
        }}
      >
        {compact && badge}
        <Box sx={{ flex: '1 1 14rem', minWidth: 0 }}>
          <Typography
            variant={compact ? 'h6' : 'h1'}
            component="h1"
            sx={{ overflowWrap: 'anywhere', ...(!compact && { fontSize: { xs: '1.75rem', sm: '2.25rem' } }) }}
          >
            {headline}
          </Typography>
          {facts.length > 0 && (
            <Typography variant={compact ? 'caption' : 'body2'} component="p">
              {facts.join(' · ')}
            </Typography>
          )}
        </Box>
        {compact && stale}
        {actions.length > 0 && <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>{actions}</Box>}
      </Box>

      {lacking.length > 0 && !guidance && !offline && !loading && (
        <Typography sx={{ mt: 1, fontWeight: 600 }}>{missingFiles(lacking)}</Typography>
      )}

      {loading && (
        <Box sx={{ mt: 2 }}>
          <WavyProgress label={`Engine is ${status}`} />
          {lastLine && !compact && (
            <Typography noWrap variant="caption" component="p" title={lastLine} sx={{ fontFamily: mono, mt: 1 }}>
              {/* The message, without the engine's timestamp and level tag. */}
              {lastLine.replace(/^\d{4}-\d\d-\d\d [\d:.]+ [A-Z]{3} /, '')}
            </Typography>
          )}
        </Box>
      )}

      {(status === 'failed' || guidance) && (
        <Box role="alert" sx={{ mt: compact ? 1 : 2 }}>
          <Typography sx={{ whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', maxHeight: 120, overflow: 'auto' }}>
            {engine.detail || 'The engine stopped unexpectedly.'}
            {status === 'failed' && engine.exit_code != null && ` (exit code ${engine.exit_code})`}
          </Typography>
          {guidance && (
            <Box
              component="code"
              aria-label="Command to run on the box"
              sx={{
                display: 'inline-block',
                mt: 1,
                px: 1.5,
                py: 1,
                borderRadius: '8px',
                bgcolor: 'md.surface',
                color: 'md.onSurface',
                fontFamily: mono,
                userSelect: 'all',
                overflowWrap: 'anywhere',
              }}
            >
              {guidance}
            </Box>
          )}
        </Box>
      )}
    </Box>
  );
}
