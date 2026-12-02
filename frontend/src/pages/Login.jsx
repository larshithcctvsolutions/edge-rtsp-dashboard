import { useState } from "react";
import {
  SITE_NAME,
  DEFAULT_SESSION_TIMEOUT_MIN,
  STORAGE_KEY_TOKEN,
  STORAGE_KEY_LAST_ACTIVITY_TS,
  STORAGE_KEY_SESSION_EXPIRY_TS,
} from "../config";

export default function Login({ onLogin, notice }) {
  const [showForm, setShowForm] = useState(Boolean(notice));
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [challenge, setChallenge] = useState("");
  const [code, setCode] = useState("");
  const [trustDevice, setTrustDevice] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");

    try {
      const formData = new URLSearchParams();
      formData.append("username", username);
      formData.append("password", password);

      const res = await fetch(challenge ? "/api/v1/auth/otp" : "/api/v1/auth/login", {
        method: "POST",
        headers: { "Content-Type": challenge ? "application/json" : "application/x-www-form-urlencoded" },
        credentials: "include",
        body: challenge ? JSON.stringify({ challenge, code, trust_device: trustDevice }) : formData,
      });

      if (res.ok) {
        const data = await res.json();
        if (data.challenge) {
          setChallenge(data.challenge);
          setPassword("");
          return;
        }
        localStorage.setItem(STORAGE_KEY_TOKEN, data.access_token);
        localStorage.setItem(STORAGE_KEY_LAST_ACTIVITY_TS, String(Date.now()));
        localStorage.setItem(STORAGE_KEY_SESSION_EXPIRY_TS, String(Date.now() + DEFAULT_SESSION_TIMEOUT_MIN * 60 * 1000));
        onLogin(data.access_token);
      } else if (res.status === 401) {
        setError(challenge ? (await res.json()).detail : "Invalid username or password");
      } else if (res.status === 429) {
        const retryAfter = res.headers.get("Retry-After");
        setError(`Too many failed attempts. Try again in ${retryAfter || "a few"} seconds.`);
      } else {
        let detail = "";
        try { detail = (await res.json())?.detail || ""; } catch { /* non-JSON body */ }
        setError(detail || `Server error (HTTP ${res.status}). Please retry.`);
      }
    } catch {
      setError("Network error connecting to server");
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="entry-page">
      <section className="entry-intro" aria-labelledby="entry-title">
        <div className="entry-brand"><img src="/scanalitix-icon.webp" alt="" /> {SITE_NAME}</div>
        <div>
          <h1 id="entry-title">Home monitoring,<br />managed on your edge device.</h1>
          <p>View your cameras, review detections, and configure how each entry is monitored.</p>
        </div>
        <ul className="entry-capabilities">
          <li><strong>Live cameras</strong><span>Check the view from each camera.</span></li>
          <li><strong>Event evidence</strong><span>Review snapshots and AI confidence.</span></li>
          <li><strong>Camera rules</strong><span>Manage detection areas and schedules.</span></li>
        </ul>
      </section>
      <section className="entry-access overview-light" aria-label="Dashboard access">
        <div className="entry-form">
          <img src="/scanalitix-logo.webp" alt={SITE_NAME} />
          {notice && <p className="entry-message" role="status">{notice}</p>}
          {showForm ? <>
            <h2>Sign in</h2>
            <form onSubmit={handleSubmit}>
              {error && <p className="entry-message" role="alert">{error}</p>}
              {challenge ? <>
                <p>Enter the six-digit code from your security mailbox. It expires after five minutes.</p>
                <label htmlFor="entry-otp">Email code</label>
                <input id="entry-otp" className="form-input" inputMode="numeric" autoComplete="one-time-code"
                  autoFocus pattern="[0-9]{6}" maxLength={6} value={code} onChange={event => setCode(event.target.value)} required />
                {window.location.protocol === "https:" && <label>
                  <input type="checkbox" checked={trustDevice} onChange={event => setTrustDevice(event.target.checked)} />
                  Trust this browser until midnight or service restart
                </label>}
              </> : <>
              <label htmlFor="entry-username">Username</label>
              <input id="entry-username" className="form-input" autoComplete="username" autoFocus
                value={username} onChange={event => setUsername(event.target.value)} required />
              <label htmlFor="entry-password">Password</label>
              <input id="entry-password" className="form-input" type="password" autoComplete="current-password"
                value={password} onChange={event => setPassword(event.target.value)} required />
              </>}
              <button type="submit" className="btn btn-primary entry-action" disabled={loading}>
                {loading ? "Signing in…" : "Sign in"}
              </button>
              <button type="button" className="btn btn-ghost" disabled={loading}
                onClick={() => {
                  setPassword(""); setError(""); setCode(""); setTrustDevice(false);
                  if (challenge) setChallenge("");
                  else setShowForm(false);
                }}>{challenge ? "Request a new code" : "Back to home"}</button>
            </form>
          </> : <>
            <h2>Dashboard access</h2>
            <p>Sign in to manage this device and view its cameras and events.</p>
            <button type="button" className="btn btn-primary entry-action" onClick={() => setShowForm(true)}>
              Continue to sign in
            </button>
          </>}
        </div>
      </section>
    </main>
  );
}
