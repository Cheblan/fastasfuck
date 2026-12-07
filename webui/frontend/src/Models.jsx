import BoltRounded from '@mui/icons-material/BoltRounded';
import CheckRounded from '@mui/icons-material/CheckRounded';
import ContentCopyRounded from '@mui/icons-material/ContentCopyRounded';
import DeleteOutlineRounded from '@mui/icons-material/DeleteOutlineRounded';
import PlayArrowRounded from '@mui/icons-material/PlayArrowRounded';
import SwapHorizRounded from '@mui/icons-material/SwapHorizRounded';
import TuneRounded from '@mui/icons-material/TuneRounded';
import ViewInArOutlined from '@mui/icons-material/ViewInArOutlined';
import WarningRounded from '@mui/icons-material/WarningRounded';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import Skeleton from '@mui/material/Skeleton';
import TextField from '@mui/material/TextField';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useState } from 'react';
import { mono } from './theme.jsx';
import { Empty, segmented } from './ui.jsx';
import { api, count, gib, missingFiles, profileUrl } from './util.js';

const NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;

function DuplicateDialog({ source, profiles, onClose, onDone }) {
  const [name, setName] = useState(`${source}-copy`.slice(0, 64));
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);

  const taken = profiles.some((p) => p.name === name);
  const problem = taken
    ? 'A profile with this name already exists.'
    : !NAME.test(name) && 'Letters, digits, . _ - (max 64), starting with a letter or digit.';

  async function submit(event) {
    event.preventDefault();
    if (problem) return;
    setBusy(true);
    try {
      await api('/api/profiles', { method: 'POST', body: { name, from: source } });
      await onDone(name);
      onClose();
    } catch (e) {
      setError(e.message);
      setBusy(false);
    }
  }

  return (
    <Dialog open onClose={onClose} maxWidth="xs" fullWidth slotProps={{ paper: { component: 'form', onSubmit: submit } }}>
      <DialogTitle>Duplicate {source}</DialogTitle>
      <DialogContent>
        <TextField
          autoFocus
          fullWidth
          label="New profile name"
          value={name}
          onChange={(e) => {
            setName(e.target.value);
            setError(null);
          }}
          error={Boolean(problem || error)}
          helperText={error || problem || undefined}
          sx={{ mt: 1 }}
        />
      </DialogContent>
      <DialogActions>
        <Button variant="text" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" variant="contained" loading={busy} disabled={Boolean(problem)}>
          Duplicate
        </Button>
      </DialogActions>
    </Dialog>
  );
}

function IconAction({ label, icon: Icon, disabled, onClick }) {
  return (
    <Tooltip title={label}>
      <span>
        <IconButton aria-label={label} disabled={disabled} onClick={onClick}>
          <Icon fontSize="small" />
        </IconButton>
      </span>
    </Tooltip>
  );
}

function ProfileRow({ profile, engine, offline, pending, onAction, onEdit, onDuplicate, onDelete }) {
  const active = engine.profile === profile.name;
  const up = ['running', 'starting', 'stopping'].includes(engine.status) || (engine.status === 'failed' && engine.exit_code == null);
  const serving = active && up;
  const broken = profile.missing.length > 0;
  const blocked = offline || Boolean(pending) || ['stopping', 'missing', 'unavailable'].includes(engine.status);
  const Lead = broken ? WarningRounded : serving ? BoltRounded : ViewInArOutlined;
  const title = profile.model_id || profile.name;
  const state = serving ? ({ running: 'Serving', starting: 'Loading', stopping: 'Stopping' }[engine.status] ?? 'Failed') : null;

  const facts = [
    profile.name !== title && profile.name,
    profile.slots && `${profile.slots} × ${profile.capacity ? count(profile.capacity) : 'default'} tokens`,
    `port ${profile.port}`,
  ].filter(Boolean);

  return (
    <Box
      component="li"
      aria-current={active ? 'true' : undefined}
      sx={{
        // The selected row takes the full round shape (M3 Expressive list selection).
        // Doubled selector: outranks the list's own item style.
        ...(active && { '&&': { bgcolor: 'md.secondaryContainer', borderRadius: '20px' }, color: 'md.onSecondaryContainer' }),
      }}
    >
      <Box
        sx={{
          display: 'grid',
          gridTemplateColumns: { xs: '48px minmax(0, 1fr)', md: '48px minmax(0, 1fr) 96px 264px' },
          columnGap: 2,
          rowGap: 1,
          alignItems: 'center',
          px: 2,
          py: 1.5,
        }}
      >
        <Box
          sx={{
            alignSelf: { xs: 'start', md: 'center' },
            width: 48,
            height: 48,
            display: 'grid',
            placeItems: 'center',
            borderRadius: '16px',
            bgcolor: broken ? 'md.errorContainer' : serving ? 'md.primary' : 'md.surfaceContainerHighest',
            color: broken ? 'md.onErrorContainer' : serving ? 'md.onPrimary' : 'md.onSurfaceVariant',
          }}
        >
          <Lead />
        </Box>

        <Box sx={{ minWidth: 0 }}>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: 1 }}>
            <Typography variant="h6" component="h3" sx={{ overflowWrap: 'anywhere' }}>
              {title}
            </Typography>
            {/* Serving, Loading and Stopping already say it. */}
            {active && (!state || state === 'Failed') && (
              <Box component="span" sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.5, typography: 'overline' }}>
                <CheckRounded sx={{ fontSize: 16 }} />
                Active
              </Box>
            )}
          </Box>
          <Typography>
            {facts.join(' · ')}
            {profile.weights_bytes != null && (
              <Box component="span" sx={{ display: { md: 'none' } }}>
                {' '}
                · {gib(profile.weights_bytes)}
              </Box>
            )}
          </Typography>
          <Typography
            noWrap
            variant="caption"
            component="p"
            title={profile.weights}
            sx={{ fontFamily: mono, opacity: 0.85, direction: 'rtl', textAlign: 'left' }}
          >
            <bdi>{profile.weights || 'default weights path'}</bdi>
          </Typography>
          {broken && (
            <Typography sx={{ color: 'md.error', fontWeight: 600, mt: 0.5 }}>
              {missingFiles(profile.missing)}
            </Typography>
          )}
        </Box>

        <Typography
          variant="subtitle1"
          aria-label={`Weights size: ${gib(profile.weights_bytes) ?? 'unknown'}`}
          sx={{ display: { xs: 'none', md: 'block' }, textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}
        >
          {gib(profile.weights_bytes) ?? '—'}
        </Typography>

        <Box sx={{ gridColumn: { xs: '1 / -1', md: 'auto' }, display: 'flex', alignItems: 'center', justifyContent: 'flex-end', gap: 0.5 }}>
          <Box sx={{ mr: { xs: 'auto', md: 1 } }}>
            {state ? (
              <Typography variant="button" sx={{ px: 1.5 }}>
                {state}
              </Typography>
            ) : (
              <Button
                variant="tonal"
                startIcon={up ? <SwapHorizRounded /> : <PlayArrowRounded />}
                disabled={blocked || broken}
                onClick={() => onAction('start', profile.name)}
                sx={{ ...(active && { bgcolor: 'md.surface' }) }}
              >
                {up ? 'Switch' : 'Start'}
              </Button>
            )}
          </Box>
          <IconAction label={`Edit ${title} settings`} icon={TuneRounded} onClick={() => onEdit(profile.name)} />
          <IconAction label={`Duplicate ${profile.name}`} icon={ContentCopyRounded} disabled={offline} onClick={() => onDuplicate(profile.name)} />
          <IconAction
            label={serving ? 'Stop the engine to delete its profile' : `Delete ${profile.name}`}
            icon={DeleteOutlineRounded}
            disabled={offline || serving}
            onClick={() => onDelete(profile.name)}
          />
        </Box>
      </Box>
    </Box>
  );
}

export default function Models({ data, offline, pending, ask, notify, refresh, onAction, onEdit }) {
  const [source, setSource] = useState(null);

  const remove = (name) =>
    ask({
      title: `Delete ${name}?`,
      body: `Removes ${name}.conf. Model files stay.`,
      confirm: 'Delete',
      danger: true,
      onConfirm: async () => {
        try {
          await api(profileUrl(name), { method: 'DELETE' });
          notify(`Deleted ${name}`);
        } catch (e) {
          notify(e.message);
        }
        refresh();
      },
    });

  return (
    <section aria-labelledby="profiles-heading">
      <Typography id="profiles-heading" variant="h6" component="h2" sx={{ mb: 1, px: 0.5 }}>
        Profiles
      </Typography>

      {!data && <Skeleton variant="rounded" height={220} />}

      {data && !data.profiles.length && (
        <Empty icon={ViewInArOutlined} title="No profiles">
          Add a .conf file to the profiles folder.
        </Empty>
      )}

      {data && data.profiles.length > 0 && (
        <Box component="ul" sx={segmented}>
          {data.profiles.map((profile) => (
            <ProfileRow
              key={profile.name}
              profile={profile}
              engine={data.engine}
              offline={offline}
              pending={pending}
              onAction={onAction}
              onEdit={onEdit}
              onDuplicate={setSource}
              onDelete={remove}
            />
          ))}
        </Box>
      )}

      {source && (
        <DuplicateDialog
          source={source}
          profiles={data.profiles}
          onClose={() => setSource(null)}
          onDone={async (name) => {
            await refresh();
            notify(`Created ${name}`);
          }}
        />
      )}
    </section>
  );
}
