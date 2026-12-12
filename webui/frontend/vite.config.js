import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  // `npm run dev` talks to a web UI server running locally. The object form keeps the
  // Host header, which the server compares with Origin on writes.
  server: { proxy: { '/api': { target: 'http://127.0.0.1:5380' } } },
  build: {
    rolldownOptions: {
      // Libraries in their own chunks: they stay cached when only the console changes.
      output: {
        codeSplitting: {
          groups: [
            { name: 'react', test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/, priority: 2 },
            { name: 'charts', test: /node_modules[\\/](@mui[\\/]x-|d3-|internmap)/, priority: 1 },
            { name: 'mui', test: /node_modules/ },
          ],
        },
      },
    },
  },
});
