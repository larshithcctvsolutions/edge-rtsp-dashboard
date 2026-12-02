import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'
import { STORAGE_KEY_TOKEN, UNSET_AUTO_LOGOUT_MIN, SESSION_VERIFY_TIMEOUT_MS, INACTIVITY_CHECK_INTERVAL_MS, UNAUTH_EVENT_NAME, PLAY_ALERT_EVENT_NAME, CONFIG_UPDATED_EVENT_NAME } from './config'

// Global fetch interceptor: automatically attaches Authorization header and credentials: "include"
// to all relative or same-origin /api/ requests so every tab, component, and subtab is authenticated.
const _originalFetch = window.fetch;
window.fetch = function (input, init = {}) {
  let url = "";
  if (typeof input === "string") {
    url = input;
  } else if (input && typeof input.url === "string") {
    url = input.url;
  }

  if (url && url.startsWith("/api/")) {
    const token = localStorage.getItem(STORAGE_KEY_TOKEN);
    const headers = new Headers(
      init?.headers || (typeof input === "object" && input?.headers ? input.headers : {})
    );
    if (token && !headers.has("Authorization")) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    const modifiedInit = {
      ...init,
      headers,
      credentials: init?.credentials || "include",
    };
    return _originalFetch.call(this, input, modifiedInit).then(res => {
      const AUTH_EXEMPT_PATHS = new Set([
        '/api/v1/auth/login',
        '/api/v1/auth/otp',
        '/api/v1/auth/verify',
        '/api/v1/auth/session',
        '/api/v1/auth/logout',
      ]);
      const isAuthEndpoint = AUTH_EXEMPT_PATHS.has(url);
      if (res.status === 401 && !isAuthEndpoint && token && localStorage.getItem(STORAGE_KEY_TOKEN) === token) {
        window.dispatchEvent(new CustomEvent(UNAUTH_EVENT_NAME));
      }
      return res;
    });
  }
  return _originalFetch.apply(this, arguments);
};

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
