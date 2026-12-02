import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// In dev, /api/* is proxied to the FastAPI server (server/main.py), which holds
// AURORA_API_KEY and forwards to Modal. The browser never sees the key.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: process.env.AURORA_PROXY_URL ?? "http://127.0.0.1:8787",
        changeOrigin: true,
      },
    },
  },
});
