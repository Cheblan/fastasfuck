import CheckRounded from '@mui/icons-material/CheckRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import ExpandMoreRounded from '@mui/icons-material/ExpandMoreRounded';
import LockOutlined from '@mui/icons-material/LockOutlined';
import MemoryRounded from '@mui/icons-material/MemoryRounded';
import Alert from '@mui/material/Alert';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Collapse from '@mui/material/Collapse';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useState } from 'react';
import { mono } from './theme.jsx';

const parentDir = (p) => {
  if (!p) return '';
  const clean = p.replace(/\/+$/, '');
  const idx = clean.lastIndexOf('/');
  return idx > 0 ? clean.slice(0, idx) : '/';
};

const homeRoot = (p) => {
  if (!p) return '';
  const m = p.match(/^(\/home\/[^/]+|\/root)(?:\/|$)/);
  return m ? m[1] : '';
};

const modeLabel = (mode) => {
  if (mode === 'systemd') return 'systemd';
  if (mode === 'container') return 'Podman / container';
  return 'bare host';
};

async function copyToClipboard(text, sourceEl) {
  if (window.isSecureContext && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback below.
    }
  }
  const container = sourceEl?.closest?.('[role="dialog"]') || document.body;
  const prevFocused = document.activeElement;
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.setAttribute('readonly', '');
  ta.style.position = 'fixed';
  ta.style.top = '-9999px';
  ta.style.left = '-9999px';
  ta.style.opacity = '0';
  container.appendChild(ta);
  ta.focus({ preventScroll: true });
  ta.select();
  ta.setSelectionRange(0, ta.value.length);
  let ok = false;
  try {
    ok = document.execCommand('copy');
  } catch {
    ok = false;
  }
  container.removeChild(ta);
  if (prevFocused && typeof prevFocused.focus === 'function') {
    prevFocused.focus({ preventScroll: true });
  }
  return ok;
}

function CopyBlock({ code, label }) {
  const [copied, setCopied] = useState(false);
  const copy = async (e) => {
    const ok = await copyToClipboard(code, e.currentTarget);
    if (!ok) return;
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <Box sx={{ mt: 0.75, mb: 1.25 }}>
      {label && (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.25 }}>
          {label}
        </Typography>
      )}
      <Box
        sx={{
          display: 'flex',
          alignItems: 'flex-start',
          gap: 1,
          p: 1.25,
          borderRadius: '10px',
          bgcolor: 'md.surfaceContainerHighest',
          fontFamily: mono,
          fontSize: '0.75rem',
          lineHeight: 1.5,
        }}
      >
        <Box component="pre" sx={{ m: 0, flex: 1, overflow: 'auto', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere', fontFamily: 'inherit' }}>
          {code}
        </Box>
        <Tooltip title={copied ? 'Copied' : 'Copy'}>
          <IconButton size="small" onClick={copy} aria-label={`Copy ${label || 'command'}`}>
            {copied ? <CheckRounded fontSize="small" /> : <ContentCopyRounded fontSize="small" />}
          </IconButton>
        </Tooltip>
      </Box>
    </Box>
  );
}

export function buildPermissionSnippets({ deployMode, engineUser, webuiUser, hasAllowHelper, weightsPath, cacheDir, promptCache, issues }) {
  const mode = deployMode || 'bare';
  const eUser = engineUser || (mode === 'systemd' ? 'fastasfuck' : 'user');
  const wUser = webuiUser || (mode === 'systemd' ? 'fastasfuck-webui' : eUser);
  const weightsDir = parentDir(weightsPath) || '/models';
  const effectiveCacheDir = cacheDir || `${parentDir(weightsDir) || '/models'}/prompt-cache`;
  const cacheOn = promptCache === 'on' || promptCache === 'disk' || promptCache === undefined || promptCache === null;
  const needsProtectHome = issues.some((i) => i.status === 'protect_home');
  const homePath = homeRoot(weightsPath) || homeRoot(effectiveCacheDir) || '/home/<user>';
  const primary = [];
  const manual = [];

  if (mode === 'systemd') {
    if (hasAllowHelper) {
      const cacheFlag = cacheOn || issues.some((i) => i.key === 'prompt-cache-dir')
        ? ` --cache-dir "${effectiveCacheDir}"`
        : ' --no-cache';
      primary.push({
        label: 'Recommended one-liner (ACLs + /home drop-ins)',
        code: `sudo fastasfuck-allow "${weightsDir}"${cacheFlag}`,
      });
    }
    const targetManual = hasAllowHelper ? manual : primary;
    targetManual.push({
      label: 'Read access to model weights (chmod or ACL)',
      code: `sudo chmod -R a+rX "${weightsDir}"\n# or without changing owner:\nsudo setfacl -R -m u:${eUser}:rX,u:${wUser}:rX "${weightsDir}"`,
    });
    if (cacheOn || issues.some((i) => i.key === 'prompt-cache-dir')) {
      targetManual.push({
        label: 'Write access for disk prompt-cache (or switch to RAM cache)',
        code: `sudo mkdir -p "${effectiveCacheDir}" && sudo chown ${eUser}:${eUser} "${effectiveCacheDir}"`,
      });
    }
    if (needsProtectHome || homeRoot(weightsPath) || homeRoot(effectiveCacheDir)) {
      targetManual.push({
        label: 'Allow models under /home in both systemd services',
        code: `sudo systemctl edit fastasfuck-server.service fastasfuck-webui.service\n# add:\n[Service]\nProtectHome=read-only\n\nsudo setfacl -m u:${eUser}:x,u:${wUser}:x "${homePath}"\nsudo systemctl daemon-reload && sudo systemctl restart fastasfuck-server.service fastasfuck-webui.service`,
      });
    }
  } else if (mode === 'container') {
    const lines = [`- ${weightsDir}:${weightsDir}:ro,Z`];
    if (cacheOn || issues.some((i) => i.key === 'prompt-cache-dir')) {
      lines.push(`- ${effectiveCacheDir}:${effectiveCacheDir}:rw,Z`);
    }
    primary.push({
      label: 'Bind mounts for compose.yaml / podman run',
      code: lines.join('\n'),
      note: 'Use :Z for SELinux (Fedora/RHEL) and ensure host cache dir is writable by the container UID (--userns=keep-id or chmod/chown).',
    });
  } else {
    primary.push({
      label: `Grant access to ${eUser}`,
      code: `chmod -R u+rX "${weightsDir}"${cacheOn ? `\nmkdir -p "${effectiveCacheDir}" && chown ${eUser} "${effectiveCacheDir}"` : ''}`,
    });
  }
  return { primary, manual };
}

export function shouldAutoShowBanner(issues, deployMode) {
  if (!issues || !issues.length) return false;
  return issues.some((i) => i.status === 'permission_denied' || i.status === 'protect_home' || (deployMode === 'container' && i.status === 'not_found'));
}

export function canOfferRamCache(issues, promptCache) {
  if (!issues || !issues.length) return false;
  const cacheIssue = issues.some(
    (i) => i.key === 'prompt-cache-dir' && (i.status === 'permission_denied' || i.status === 'protect_home' || i.status === 'not_found'),
  );
  const diskEnabled = promptCache === 'on' || promptCache === 'disk' || promptCache === undefined || promptCache === null;
  return cacheIssue && diskEnabled;
}

export function PermissionsAlert({ env, weightsPath, cacheDir, promptCache, issues, onOpenHelp, onSwitchRamCache, switchingRam }) {
  const [showManual, setShowManual] = useState(false);
  const mode = env?.deploy_mode || 'bare';
  if (!shouldAutoShowBanner(issues, mode)) return null;
  const { primary, manual } = buildPermissionSnippets({
    deployMode: mode,
    engineUser: env?.engine_user,
    webuiUser: env?.webui_user,
    hasAllowHelper: env?.has_allow_helper,
    weightsPath,
    cacheDir,
    promptCache,
    issues,
  });
  const offerRam = Boolean(onSwitchRamCache) && canOfferRamCache(issues, promptCache);
  const summary = issues
    .filter((i) => i.status === 'permission_denied' || i.status === 'protect_home' || (mode === 'container' && i.status === 'not_found'))
    .map((i) => `${i.key} (${i.status})`)
    .join(', ');
  return (
    <Alert
      severity="warning"
      icon={<LockOutlined fontSize="small" />}
      sx={{ mb: 1.5, borderRadius: '14px' }}
      action={
        <Button size="small" color="inherit" onClick={onOpenHelp} sx={{ textTransform: 'none', whiteSpace: 'nowrap' }}>
          All tips
        </Button>
      }
    >
      <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
        Path access issue ({modeLabel(mode)}): {summary}
      </Typography>
      {offerRam && (
        <Box sx={{ my: 0.75 }}>
          <Button
            size="small"
            variant="contained"
            color="warning"
            startIcon={<MemoryRounded fontSize="small" />}
            disabled={switchingRam}
            onClick={onSwitchRamCache}
            sx={{ textTransform: 'none', borderRadius: '8px' }}
          >
            {switchingRam ? 'Switching…' : 'Use RAM prompt cache (no disk setup)'}
          </Button>
        </Box>
      )}
      {primary.slice(0, 2).map((b, idx) => (
        <Box key={idx}>
          <CopyBlock code={b.code} label={b.label} />
          {b.note && (
            <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: -0.75, mb: 0.75 }}>
              {b.note}
            </Typography>
          )}
        </Box>
      ))}
      {manual.length > 0 && (
        <Box sx={{ mt: 0.5 }}>
          <Button
            size="small"
            color="inherit"
            endIcon={<ExpandMoreRounded sx={{ transform: showManual ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s' }} />}
            onClick={() => setShowManual((v) => !v)}
            sx={{ textTransform: 'none', px: 0.5 }}
          >
            Manual commands
          </Button>
          <Collapse in={showManual}>
            {manual.map((b, idx) => (
              <Box key={idx}>
                <CopyBlock code={b.code} label={b.label} />
              </Box>
            ))}
          </Collapse>
        </Box>
      )}
    </Alert>
  );
}

export function PermissionsDialog({ open, onClose, env, weightsPath, cacheDir, promptCache, issues }) {
  const [showManual, setShowManual] = useState(false);
  const mode = env?.deploy_mode || 'bare';
  const { primary, manual } = buildPermissionSnippets({
    deployMode: mode,
    engineUser: env?.engine_user,
    webuiUser: env?.webui_user,
    hasAllowHelper: env?.has_allow_helper,
    weightsPath,
    cacheDir,
    promptCache,
    issues: issues || [],
  });
  return (
    <Dialog open={open} onClose={onClose} maxWidth="sm" fullWidth>
      <DialogTitle sx={{ display: 'flex', alignItems: 'center', gap: 1 }}>
        <LockOutlined fontSize="small" />
        Permissions & mounts
        <Chip size="small" label={modeLabel(mode)} sx={{ ml: 'auto' }} />
      </DialogTitle>
      <DialogContent dividers sx={{ py: 1.5 }}>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 1.5 }}>
          Detected runtime: <b>{modeLabel(mode)}</b>
          {env?.engine_user ? ` (engine user: ${env.engine_user}` : ''}
          {env?.webui_user && env?.engine_user && mode === 'systemd' ? `, webui: ${env.webui_user})` : env?.engine_user ? ')' : ''}.
          Commands below use the paths from the selected profile.
        </Typography>
        {primary.map((b, idx) => (
          <Box key={idx}>
            <CopyBlock code={b.code} label={b.label} />
            {b.note && (
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mt: -0.75, mb: 1 }}>
                {b.note}
              </Typography>
            )}
          </Box>
        ))}
        {manual.length > 0 && (
          <Box sx={{ mt: 0.5 }}>
            <Button
              size="small"
              color="inherit"
              endIcon={<ExpandMoreRounded sx={{ transform: showManual ? 'rotate(180deg)' : 'none', transition: 'transform 0.15s' }} />}
              onClick={() => setShowManual((v) => !v)}
              sx={{ textTransform: 'none', px: 0.5 }}
            >
              Manual commands
            </Button>
            <Collapse in={showManual}>
              {manual.map((b, idx) => (
                <Box key={idx}>
                  <CopyBlock code={b.code} label={b.label} />
                </Box>
              ))}
            </Collapse>
          </Box>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Close</Button>
      </DialogActions>
    </Dialog>
  );
}
