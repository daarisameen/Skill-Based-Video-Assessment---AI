/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Where the AI service's app API runs; see config.ts for the defaults. */
  readonly VITE_API_BASE_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
