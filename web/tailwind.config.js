/**
 * One fixed theme: no runtime theming. `primary` and `secondary` carry the usual 50..900 shades plus
 * 10..90 (the colour at 10%..90% opacity) and a DEFAULT, so classes like `bg-primary`, `bg-primary/10`,
 * `bg-primary-10` and `text-primary-700` all work. Change the hex values below to re-brand.
 */

const PRIMARY = '#0f766e';
const SECONDARY = '#4f46e5';

/** 10..90: the colour at that opacity. 50 stays the light shade (Tailwind's usual meaning). */
function tints(hex) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  return Object.fromEntries([10, 20, 30, 40, 60, 70, 80, 90].map((step) => [step, `rgba(${r}, ${g}, ${b}, ${step / 100})`]));
}

/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        primary: {
          ...tints(PRIMARY),
          50: '#f0fdfa',
          100: '#ccfbf1',
          200: '#99f6e4',
          300: '#5eead4',
          400: '#2dd4bf',
          500: '#14b8a6',
          600: '#0d9488',
          700: '#0f766e',
          800: '#115e59',
          900: '#134e4a',
          DEFAULT: PRIMARY,
        },
        secondary: {
          ...tints(SECONDARY),
          50: '#eef2ff',
          100: '#e0e7ff',
          200: '#c7d2fe',
          300: '#a5b4fc',
          400: '#818cf8',
          500: '#6366f1',
          600: '#4f46e5',
          700: '#4338ca',
          800: '#3730a3',
          900: '#312e81',
          DEFAULT: SECONDARY,
        },
        'gradient-from': PRIMARY,
        'gradient-to': SECONDARY,
      },
    },
  },
  plugins: [],
};
