import CloseRounded from '@mui/icons-material/CloseRounded';
import InfoOutlined from '@mui/icons-material/InfoOutlined';
import SearchRounded from '@mui/icons-material/SearchRounded';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import ClickAwayListener from '@mui/material/ClickAwayListener';
import Dialog from '@mui/material/Dialog';
import DialogActions from '@mui/material/DialogActions';
import DialogContent from '@mui/material/DialogContent';
import DialogTitle from '@mui/material/DialogTitle';
import IconButton from '@mui/material/IconButton';
import InputBase from '@mui/material/InputBase';
import Tooltip from '@mui/material/Tooltip';
import Typography from '@mui/material/Typography';
import { useState } from 'react';

/** For headings that screen readers need and sighted users get from the navigation. */
export const srOnly = { position: 'absolute', width: '1px', height: '1px', overflow: 'hidden', clip: 'rect(0 0 0 0)', whiteSpace: 'nowrap' };

/** Help behind an icon (M3 rich tooltip): hover, focus or tap opens it; Escape or a tap elsewhere closes it. */
export function Info({ label, children }) {
  const [open, setOpen] = useState(false);
  return (
    <ClickAwayListener onClickAway={() => setOpen(false)}>
      <span>
        <Tooltip
          describeChild
          disableTouchListener
          open={open}
          onOpen={() => setOpen(true)}
          onClose={() => setOpen(false)}
          title={children}
          slotProps={{
            tooltip: {
              sx: {
                maxWidth: 360,
                p: 1.5,
                borderRadius: '12px',
                typography: 'body2',
                bgcolor: 'md.surfaceContainerHigh',
                color: 'md.onSurface',
                boxShadow: '0 4px 8px 3px rgb(0 0 0 / .15), 0 1px 3px rgb(0 0 0 / .3)',
              },
            },
          }}
        >
          <IconButton size="small" aria-label={label} onClick={() => setOpen(true)} sx={{ width: 28, height: 28 }}>
            <InfoOutlined sx={{ fontSize: 18 }} />
          </IconButton>
        </Tooltip>
      </span>
    </ClickAwayListener>
  );
}

/** M3 Expressive segmented list: 2px gaps, large outer and small inner corners. */
export const segmented = {
  listStyle: 'none',
  p: 0,
  m: 0,
  display: 'flex',
  flexDirection: 'column',
  gap: '2px',
  '& > li': { bgcolor: 'md.surfaceContainer', borderRadius: '4px', minWidth: 0 },
  '& > li:first-of-type': { borderTopLeftRadius: '20px', borderTopRightRadius: '20px' },
  '& > li:last-of-type': { borderBottomLeftRadius: '20px', borderBottomRightRadius: '20px' },
};

export function SearchField({ label, value, onChange, sx }) {
  return (
    <InputBase
      value={value}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={(e) => e.key === 'Escape' && onChange('')}
      placeholder={label}
      inputProps={{ 'aria-label': label, spellCheck: false }}
      startAdornment={<SearchRounded sx={{ mr: 1.5, color: 'md.onSurfaceVariant' }} />}
      endAdornment={
        value && (
          <IconButton size="small" aria-label="Clear" onClick={() => onChange('')}>
            <CloseRounded fontSize="small" />
          </IconButton>
        )
      }
      sx={{
        height: 48,
        pl: 2,
        pr: 1,
        borderRadius: '24px',
        bgcolor: 'md.surfaceContainerHigh',
        '&.Mui-focused': { outline: 2, outlineColor: 'md.primary', outlineStyle: 'solid' },
        ...sx,
      }}
    />
  );
}

export function ConfirmDialog({ request, onClose }) {
  const { title, body, confirm, danger, onConfirm } = request ?? {};
  return (
    <Dialog open={Boolean(request)} onClose={onClose} maxWidth="xs" fullWidth>
      <DialogTitle>{title}</DialogTitle>
      <DialogContent>{body}</DialogContent>
      <DialogActions>
        <Button variant="text" onClick={onClose}>
          Cancel
        </Button>
        <Button
          variant="contained"
          color={danger ? 'error' : 'primary'}
          onClick={() => {
            onClose();
            onConfirm();
          }}
        >
          {confirm}
        </Button>
      </DialogActions>
    </Dialog>
  );
}

export function Empty({ icon: Icon, title, children }) {
  return (
    <Box sx={{ display: 'grid', justifyItems: 'center', textAlign: 'center', gap: 1.5, py: 5, px: 2 }}>
      <Box
        sx={{
          width: 72,
          height: 72,
          display: 'grid',
          placeItems: 'center',
          borderRadius: '28px',
          bgcolor: 'md.surfaceContainerHigh',
          color: 'md.onSurfaceVariant',
        }}
      >
        <Icon sx={{ fontSize: 32 }} />
      </Box>
      <Typography variant="h5" component="h2">
        {title}
      </Typography>
      {children && <Typography sx={{ color: 'md.onSurfaceVariant', overflowWrap: 'anywhere' }}>{children}</Typography>}
    </Box>
  );
}

// M3 Expressive wavy indicator, indeterminate: the engine does not report load progress.
const wave =
  "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='40' height='12'%3E%3Cpath d='M0 6Q10 0 20 6T40 6' fill='none' stroke='black' stroke-width='4'/%3E%3C/svg%3E\")";

export function WavyProgress({ label }) {
  return (
    <Box
      role="progressbar"
      aria-label={label}
      sx={{
        height: 12,
        bgcolor: 'md.primary',
        maskImage: wave,
        maskRepeat: 'repeat-x',
        animation: 'wave 1s linear infinite',
        '@keyframes wave': { to: { maskPosition: '40px 0' } },
      }}
    />
  );
}
