/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        bg: '#141414',
        panel: '#1e1e1e',
        cell: '#191919',
        cellBorder: '#2e2e2e',
        hexGreen: '#8be04e',
        hexRedMuted: '#6b3346',
        hexRed: '#b84a6b',
      },
    },
  },
  plugins: [],
};
