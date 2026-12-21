/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          900: "#0f172a",
          800: "#1e293b",
          700: "#334155",
        },
        tealbrand: {
          700: "#0f766e",
          600: "#0d9488",
          50: "#f0fdfa",
        },
      },
    },
  },
  plugins: [],
};
