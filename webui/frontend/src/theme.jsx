// Material 3 on top of MUI (which ships Material 2): colour roles, type scale,
// shapes, state layers and component styles all live here.
import CheckRounded from '@mui/icons-material/CheckRounded';
import { createTheme } from '@mui/material/styles';

// M3 baseline scheme, plus success / warning custom colours for engine state.
const light = {
  primary: '#6750A4', onPrimary: '#FFFFFF', primaryContainer: '#EADDFF', onPrimaryContainer: '#4F378B',
  secondary: '#625B71', onSecondary: '#FFFFFF', secondaryContainer: '#E8DEF8', onSecondaryContainer: '#4A4458',
  tertiaryContainer: '#FFD8E4', onTertiaryContainer: '#633B48',
  error: '#B3261E', onError: '#FFFFFF', errorContainer: '#F9DEDC', onErrorContainer: '#8C1D18',
  success: '#146C2E', successContainer: '#C4EED0', onSuccessContainer: '#0F5223',
  warning: '#795900', warningContainer: '#FFDF9E', onWarningContainer: '#5C4300',
  surface: '#FEF7FF', onSurface: '#1D1B20', onSurfaceVariant: '#49454F',
  surfaceContainerLowest: '#FFFFFF', surfaceContainerLow: '#F7F2FA', surfaceContainer: '#F3EDF7',
  surfaceContainerHigh: '#ECE6F0', surfaceContainerHighest: '#E6E0E9',
  outline: '#79747E', outlineVariant: '#CAC4D0',
  inverseSurface: '#322F35', inverseOnSurface: '#F5EFF7', inversePrimary: '#D0BCFF',
  chart1: '#6750A4', chart2: '#B25E02', chart3: '#006A6A', chart4: '#BA1A1A',
  chart5: '#005AC1', chart6: '#146C2E', chart7: '#984061', chart8: '#006783',
};

const dark = {
  primary: '#D0BCFF', onPrimary: '#381E72', primaryContainer: '#4F378B', onPrimaryContainer: '#EADDFF',
  secondary: '#CCC2DC', onSecondary: '#332D41', secondaryContainer: '#4A4458', onSecondaryContainer: '#E8DEF8',
  tertiaryContainer: '#633B48', onTertiaryContainer: '#FFD8E4',
  error: '#F2B8B5', onError: '#601410', errorContainer: '#8C1D18', onErrorContainer: '#F9DEDC',
  success: '#6DD58C', successContainer: '#0F5223', onSuccessContainer: '#C4EED0',
  warning: '#F5BF48', warningContainer: '#5C4300', onWarningContainer: '#FFDF9E',
  surface: '#141218', onSurface: '#E6E0E9', onSurfaceVariant: '#CAC4D0',
  surfaceContainerLowest: '#0F0D13', surfaceContainerLow: '#1D1B20', surfaceContainer: '#211F26',
  surfaceContainerHigh: '#2B2930', surfaceContainerHighest: '#36343B',
  outline: '#938F99', outlineVariant: '#49454F',
  inverseSurface: '#E6E0E9', inverseOnSurface: '#322F35', inversePrimary: '#6750A4',
  chart1: '#9A82DB', chart2: '#E5953A', chart3: '#4FD8D8', chart4: '#F28B82',
  chart5: '#8AB4F8', chart6: '#6DD58C', chart7: '#F48FB1', chart8: '#67D4FF',
};

const scheme = (c) => ({
  palette: {
    md: c,
    primary: { main: c.primary, contrastText: c.onPrimary },
    secondary: { main: c.secondary, contrastText: c.onSecondary },
    error: { main: c.error, contrastText: c.onError },
    success: { main: c.success },
    warning: { main: c.warning },
    background: { default: c.surface, paper: c.surfaceContainerLow },
    text: { primary: c.onSurface, secondary: c.onSurfaceVariant },
    divider: c.outlineVariant,
    action: { active: c.onSurfaceVariant },
  },
});

export const mono = 'ui-monospace, "SF Mono", "Cascadia Mono", "DejaVu Sans Mono", Menlo, Consolas, monospace';
export const ease = 'cubic-bezier(.2, 0, 0, 1)';
export const mix = (color, percent) => `color-mix(in srgb, ${color} ${percent}%, transparent)`;

// M3 type scale: size / line height / weight / tracking, in px.
const type = (size, line, weight = 400, tracking = 0) => ({
  fontSize: `${size / 16}rem`,
  lineHeight: `${line / 16}rem`,
  fontWeight: weight,
  letterSpacing: `${tracking / 16}rem`,
});

const md = (theme) => theme.vars.palette.md;

const disabledFill = (theme) => ({
  backgroundColor: mix(md(theme).onSurface, 12),
  color: mix(md(theme).onSurface, 38),
});

export default createTheme({
  cssVariables: { colorSchemeSelector: 'data' },
  colorSchemes: { light: scheme(light), dark: scheme(dark) },
  shape: { borderRadius: 4 },
  typography: {
    fontFamily: '"Roboto Flex Variable", Roboto, system-ui, sans-serif',
    h1: type(36, 44, 500), // display small, emphasized
    h2: type(28, 36, 500), // headline medium
    h3: type(24, 32, 500), // headline small
    h4: type(24, 32, 400),
    h5: type(22, 28, 500), // title large
    h6: type(16, 24, 600, 0.15), // title medium, emphasized
    subtitle1: type(16, 24, 500, 0.15),
    subtitle2: type(14, 20, 600, 0.1),
    body1: type(16, 24, 400, 0.15),
    body2: type(14, 20, 400, 0.25),
    button: { ...type(14, 20, 500, 0.1), textTransform: 'none' },
    caption: type(12, 16, 400, 0.4),
    overline: { ...type(12, 16, 500, 0.5), textTransform: 'none' }, // label medium
  },
  components: {
    MuiCssBaseline: {
      styleOverrides: (theme) => ({
        body: {
          ...theme.typography.body2,
          scrollbarColor: `${md(theme).outlineVariant} transparent`,
          textUnderlineOffset: '0.2em',
        },
        '::selection': { backgroundColor: md(theme).primaryContainer, color: md(theme).onPrimaryContainer },
        'input, textarea': { caretColor: md(theme).primary },
        'h1, h2, h3': { textWrap: 'balance' },
        '@media (prefers-reduced-motion: reduce)': {
          '*, *::before, *::after': {
            animationDuration: '0.01ms !important',
            animationIterationCount: '1 !important',
            transitionDuration: '0.01ms !important',
          },
        },
      }),
    },

    // State layers (hover 8%, focus / pressed 10%) and the M3 focus ring.
    MuiButtonBase: {
      styleOverrides: {
        root: ({ theme }) => ({
          '&::after': {
            content: '""',
            position: 'absolute',
            inset: 0,
            borderRadius: 'inherit',
            backgroundColor: 'currentColor',
            opacity: 0,
            pointerEvents: 'none',
            transition: 'opacity 150ms',
          },
          '@media (hover: hover)': { '&:hover::after': { opacity: 0.08 } },
          '&:active::after, &.Mui-focusVisible::after': { opacity: 0.1 },
          '&.Mui-focusVisible': { outline: `3px solid ${md(theme).secondary}`, outlineOffset: 2 },
        }),
      },
    },

    MuiButton: {
      defaultProps: { disableElevation: true },
      styleOverrides: {
        // Pill at rest, squarer while pressed (M3 Expressive shape morph).
        root: ({ theme }) => ({
          height: 40,
          minWidth: 0,
          padding: '0 20px',
          borderRadius: 12,
          whiteSpace: 'nowrap',
          transition: `border-radius 200ms ${ease}`,
          '&:active': { borderRadius: 8 },
          '&.Mui-disabled': { color: mix(md(theme).onSurface, 38) },
          variants: [
            {
              props: { size: 'small' },
              style: { height: 32, padding: '0 14px', borderRadius: 10, '&:active': { borderRadius: 6 } },
            },
            {
              props: { size: 'large' },
              style: {
                ...theme.typography.subtitle1,
                height: 56,
                padding: '0 28px',
                borderRadius: 16,
                '&:active': { borderRadius: 10 },
              },
            },
            ...['primary', 'error'].map((color) => ({
              props: { variant: 'contained', color },
              style: {
                backgroundColor: theme.vars.palette[color].main,
                color: theme.vars.palette[color].contrastText,
                '&:hover': { backgroundColor: theme.vars.palette[color].main },
                '&.Mui-disabled': disabledFill(theme),
              },
            })),
            {
              props: { variant: 'tonal' },
              style: {
                backgroundColor: md(theme).secondaryContainer,
                color: md(theme).onSecondaryContainer,
                '&.Mui-disabled': disabledFill(theme),
              },
            },
            {
              props: { variant: 'outlined' },
              style: {
                border: `1px solid ${md(theme).outline}`,
                color: 'inherit',
                '&:hover': { border: `1px solid ${md(theme).outline}`, backgroundColor: 'transparent' },
                '&.Mui-disabled': { border: `1px solid ${mix(md(theme).onSurface, 12)}` },
              },
            },
            {
              props: { variant: 'text' },
              style: { padding: '0 12px', '&:hover': { backgroundColor: 'transparent' } },
            },
          ],
        }),
        startIcon: { marginLeft: -4, marginRight: 8 },
      },
    },

    MuiIconButton: {
      styleOverrides: {
        root: ({ theme }) => ({
          width: 40,
          height: 40,
          transition: `border-radius 200ms ${ease}`,
          '&:hover': { backgroundColor: 'transparent' },
          '&:active': { borderRadius: 12 },
          '&.Mui-disabled': { color: mix(md(theme).onSurface, 38) },
          variants: [{ props: { size: 'small' }, style: { width: 32, height: 32 } }],
        }),
      },
    },

    MuiSwitch: {
      defaultProps: {
        disableRipple: true,
        icon: <span className="thumb" />,
        checkedIcon: (
          <span className="thumb">
            <CheckRounded />
          </span>
        ),
      },
      styleOverrides: {
        root: { width: 52, height: 32, padding: 0, overflow: 'visible', flexShrink: 0 },
        switchBase: ({ theme }) => ({
          width: 32,
          height: 32,
          padding: 0,
          top: 0,
          left: 0,
          color: md(theme).outline,
          '&::after': { inset: -4, borderRadius: '50%' },
          '&:hover': { backgroundColor: 'transparent' },
          '& .MuiSwitch-input': { left: 0, width: 52 },
          '& .thumb': {
            width: 16,
            height: 16,
            borderRadius: '50%',
            backgroundColor: 'currentColor',
            display: 'grid',
            placeItems: 'center',
            transition: `width 150ms ${ease}, height 150ms ${ease}`,
          },
          '&:active .thumb': { width: 28, height: 28 },
          '&.Mui-checked': {
            transform: 'translateX(20px)',
            color: md(theme).primary,
            '&:hover': { backgroundColor: 'transparent' },
            '& .MuiSwitch-input': { left: -20 },
            '& .thumb': { width: 24, height: 24, backgroundColor: md(theme).onPrimary },
            '&:active .thumb': { width: 28, height: 28 },
            '& svg': { fontSize: 16, color: md(theme).primary },
          },
          '&.Mui-checked + .MuiSwitch-track': {
            backgroundColor: md(theme).primary,
            borderColor: md(theme).primary,
            opacity: 1,
          },
          '&.Mui-disabled': { opacity: 0.38 },
          '&.Mui-disabled + .MuiSwitch-track': { opacity: 0.38 },
        }),
        track: ({ theme }) => ({
          boxSizing: 'border-box',
          width: 52,
          height: 32,
          borderRadius: 16,
          border: `2px solid ${md(theme).outline}`,
          backgroundColor: md(theme).surfaceContainerHighest,
          opacity: 1,
        }),
      },
    },

    // Connected button group (replaces the segmented button in M3 Expressive).
    MuiToggleButtonGroup: { styleOverrides: { root: { gap: 2 } } },
    MuiToggleButton: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.button,
          height: 40,
          padding: '0 16px',
          gap: 8,
          border: 0,
          color: md(theme).onSecondaryContainer,
          backgroundColor: md(theme).secondaryContainer,
          transition: `border-radius 200ms ${ease}`,
          '&:hover': { backgroundColor: md(theme).secondaryContainer },
          '&.MuiToggleButtonGroup-grouped': { border: 0, margin: 0, borderRadius: 6 },
          '&.MuiToggleButtonGroup-firstButton': { borderRadius: '12px 6px 6px 12px' },
          '&.MuiToggleButtonGroup-lastButton': { borderRadius: '6px 12px 12px 6px' },
          '&.Mui-selected, &.Mui-selected:hover': {
            backgroundColor: md(theme).secondary,
            color: md(theme).onSecondary,
            borderRadius: 12,
          },
        }),
      },
    },

    MuiTextField: { defaultProps: { size: 'small' } },
    MuiInputBase: {
      styleOverrides: {
        input: ({ theme }) => ({
          '&::placeholder': { color: md(theme).onSurfaceVariant, opacity: 1 },
        }),
      },
    },
    MuiOutlinedInput: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          borderRadius: 8,
          '& .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).outline },
          // The notch is measured by this legend: keep it the size and weight of the floating label.
          '& .MuiOutlinedInput-notchedOutline legend': { fontSize: '0.75rem', fontWeight: 500, letterSpacing: '0.15px' },
          '&:hover .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).onSurface },
          '&.Mui-focused .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).primary, borderWidth: 2 },
          '&.Mui-error .MuiOutlinedInput-notchedOutline': { borderColor: md(theme).error },
        }),
      },
    },
    MuiInputLabel: {
      styleOverrides: { root: ({ theme }) => ({ color: md(theme).onSurfaceVariant, fontWeight: 500 }) },
    },
    MuiFormHelperText: {
      styleOverrides: { root: ({ theme }) => ({ ...theme.typography.caption, margin: '4px 12px 0' }) },
    },

    // Tonal surfaces instead of elevation shadows.
    MuiPaper: {
      defaultProps: { elevation: 0 },
      styleOverrides: { root: { backgroundImage: 'none' } },
    },
    MuiMenu: {
      styleOverrides: {
        paper: ({ theme }) => ({
          marginTop: 4,
          borderRadius: 12,
          backgroundColor: md(theme).surfaceContainer,
          boxShadow: '0 4px 8px 3px rgb(0 0 0 / .12), 0 1px 3px rgb(0 0 0 / .2)',
        }),
        list: { padding: 4 },
      },
    },
    MuiMenuItem: {
      styleOverrides: {
        root: ({ theme }) => ({
          minHeight: 44,
          borderRadius: 8,
          '&:hover, &.Mui-focusVisible': { backgroundColor: 'transparent' },
          '&.Mui-focusVisible': { outlineOffset: -3 },
          '&.Mui-selected, &.Mui-selected:hover, &.Mui-selected.Mui-focusVisible': {
            backgroundColor: md(theme).secondaryContainer,
            color: md(theme).onSecondaryContainer,
          },
        }),
      },
    },

    MuiDialog: {
      styleOverrides: {
        paper: ({ theme }) => ({
          margin: 24,
          borderRadius: 20,
          backgroundColor: md(theme).surfaceContainerHigh,
          boxShadow: 'none',
        }),
      },
    },
    MuiDialogTitle: {
      styleOverrides: {
        root: ({ theme }) => ({ ...theme.typography.h4, padding: '24px 24px 16px', overflowWrap: 'anywhere' }),
      },
    },
    MuiDialogContent: {
      styleOverrides: { root: ({ theme }) => ({ padding: '0 24px', color: md(theme).onSurfaceVariant }) },
    },
    MuiDialogActions: { styleOverrides: { root: { padding: '12px 24px 16px', gap: 8, '& > :not(style) ~ :not(style)': { margin: 0 } } } },

    MuiTooltip: {
      defaultProps: { enterDelay: 400 },
      styleOverrides: {
        tooltip: ({ theme }) => ({
          ...theme.typography.caption,
          borderRadius: 4,
          padding: '4px 8px',
          backgroundColor: md(theme).inverseSurface,
          color: md(theme).inverseOnSurface,
        }),
      },
    },

    MuiSnackbarContent: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          borderRadius: 12,
          backgroundColor: md(theme).inverseSurface,
          color: md(theme).inverseOnSurface,
          '& .MuiButtonBase-root': { color: md(theme).inversePrimary },
        }),
      },
    },

    MuiAlert: {
      styleOverrides: {
        root: ({ theme }) => ({
          ...theme.typography.body2,
          borderRadius: 12,
          alignItems: 'center',
          variants: [
            ['error', 'errorContainer', 'onErrorContainer'],
            ['warning', 'warningContainer', 'onWarningContainer'],
            ['info', 'secondaryContainer', 'onSecondaryContainer'],
          ].map(([severity, background, color]) => ({
            props: { severity },
            style: {
              backgroundColor: md(theme)[background],
              color: md(theme)[color],
              '& .MuiAlert-icon': { color: 'inherit' },
            },
          })),
        }),
      },
    },

    MuiTableCell: {
      styleOverrides: {
        root: ({ theme }) => ({ borderBottomColor: md(theme).outlineVariant, padding: '8px 16px' }),
        head: ({ theme }) => ({ ...theme.typography.overline, color: md(theme).onSurfaceVariant }),
      },
    },

    MuiAutocomplete: {
      styleOverrides: {
        paper: ({ theme }) => ({
          marginTop: 4,
          borderRadius: 12,
          backgroundColor: md(theme).surfaceContainer,
          boxShadow: '0 4px 8px 3px rgb(0 0 0 / .12), 0 1px 3px rgb(0 0 0 / .2)',
        }),
        groupLabel: ({ theme }) => ({
          ...theme.typography.overline,
          lineHeight: '2rem',
          backgroundColor: md(theme).surfaceContainer,
          color: md(theme).primary,
        }),
        option: { borderRadius: 8, marginInline: 4, overflowWrap: 'anywhere' },
        groupUl: { '& .MuiAutocomplete-option': { paddingLeft: 12 } },
      },
    },

    MuiChartsTooltip: {
      styleOverrides: {
        paper: ({ theme }) => ({
          borderRadius: 12,
          border: 0,
          backgroundColor: md(theme).surfaceContainerHighest,
          boxShadow: '0 4px 8px 3px rgb(0 0 0 / .15), 0 1px 3px rgb(0 0 0 / .3)',
        }),
      },
    },

    MuiSkeleton: {
      styleOverrides: {
        root: ({ theme }) => ({ backgroundColor: md(theme).surfaceContainerHigh }),
        rounded: { borderRadius: 16 },
      },
    },
  },
});
