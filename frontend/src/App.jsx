import React, { Suspense, lazy, useState, useEffect, useCallback } from "react";
import { BrowserRouter as Router, Routes, Route, NavLink, useLocation } from "react-router-dom";

import { DashboardDialog } from "./components/DashboardDetails";
import Login from "./pages/Login";

const Overview = lazy(() => import("./pages/Overview"));
const LiveCameras = lazy(() => import("./pages/LiveCameras"));
const AIAnalytics = lazy(() => import("./pages/AIAnalytics"));
const Events = lazy(() => import("./pages/Events"));
const Snapshots = lazy(() => import("./pages/Snapshots"));
const People = lazy(() => import("./pages/People"));
const Settings = lazy(() => import("./pages/Settings"));
import { PiPProvider } from "./context/PiPContext";
import { WebSocketProvider } from "./context/WebSocketContext";
import { useWebSocket, useWebSocketEvent } from "./hooks/useWebSocket";
import FloatingPiP from "./components/FloatingPiP";
import ErrorBoundary from "./components/ErrorBoundary";
import { playAlertChime } from "./utils/audio";
import {
  SITE_NAME,
  LOGIN_TAGLINE,
  DEFAULT_SESSION_TIMEOUT_MIN,
  MIN_SESSION_TIMEOUT_MIN,
  MAX_SESSION_TIMEOUT_MIN,
  UNSET_AUTO_LOGOUT_MIN,
  SESSION_VERIFY_TIMEOUT_MS,
  INACTIVITY_CHECK_INTERVAL_MS,
  STORAGE_KEY_TOKEN,
  STORAGE_KEY_SIDEBAR_COLLAPSED,
  STORAGE_KEY_ALERT_SOUND_MUTED,
  STORAGE_KEY_LAST_ACTIVITY_TS,
  STORAGE_KEY_SESSION_EXPIRY_TS,
  UNAUTH_EVENT_NAME,
  PLAY_ALERT_EVENT_NAME,
  CONFIG_UPDATED_EVENT_NAME,
} from "./config";

/* ── SVG Icons (inline to avoid MUI dep weight) ─────────────────── */
const Icons = {
  Dashboard: () => (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>
    </svg>
  ),
  Camera: () => (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>
    </svg>
  ),
  Bell: () => (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/>
    </svg>
  ),
  Image: () => (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/>
    </svg>
  ),
  Settings: () => (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z"/>
    </svg>
  ),
  Cpu: () => (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>
    </svg>
  ),
  Shield: () => (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
    </svg>
  ),
  LogOut: () => (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
      <polyline points="16 17 21 12 16 7" />
      <line x1="21" y1="12" x2="9" y2="12" />
    </svg>
  ),
  Brain: () => (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 2a7 7 0 0 0-7 7c0 2.38 1.19 4.47 3 5.74V17a2 2 0 0 0 2 2h4a2 2 0 0 0 2-2v-2.26c1.81-1.27 3-3.36 3-5.74a7 7 0 0 0-7-7z"/>
      <path d="M9 21h6"/>
      <path d="M10 17v4"/>
      <path d="M14 17v4"/>
    </svg>
  ),
};

const NAV_ITEMS = [
  { path: "/", label: "Overview", icon: Icons.Dashboard },
  { path: "/cameras", label: "Live Cameras", icon: Icons.Camera },
  { path: "/ai-analytics", label: "AI Analytics", icon: Icons.Brain },
  { path: "/events", label: "Events", icon: Icons.Bell },
  { path: "/snapshots", label: "Snapshots", icon: Icons.Image },
  { path: "/people", label: "Known People", icon: Icons.Shield },
  { path: "/settings", label: "Settings", icon: Icons.Settings },
];

function Sidebar({ collapsed, toggleCollapsed }) {
  const location = useLocation();
  const [unreadCount, setUnreadCount] = useState(0);

  const chimedEventIdsRef = React.useRef(new Set());
  const lastFetchAtRef = React.useRef(0);

  const fetchUnread = React.useCallback(() => {
    lastFetchAtRef.current = Date.now();
    fetch("/api/v1/events/unacknowledged/count")
      .then(r => r.ok ? r.json() : null)
      .then(d => { if (d && d.count !== undefined) setUnreadCount(d.count); })
      .catch(() => {});
  }, []);

  useEffect(() => {
    fetchUnread();
    const id = setInterval(fetchUnread, 30000);
    window.addEventListener("unread_count_updated", fetchUnread);
    return () => {
      clearInterval(id);
      window.removeEventListener("unread_count_updated", fetchUnread);
    };
  }, [fetchUnread]);

  useWebSocketEvent((data) => {
    if (!data) return;
    if (data.action === "purge_completed" || data.type === "purge_completed") {
      setUnreadCount(0);
    } else if (data.action === "acknowledge_all") {
      setUnreadCount(0);
    } else if (data.action === "acknowledge_batch" && data.count) {
      setUnreadCount(c => Math.max(0, c - data.count));
    } else if (data.action === "acknowledge_event") {
      setUnreadCount(c => Math.max(0, c - 1));
    } else {
      if (Date.now() - lastFetchAtRef.current > 2000) fetchUnread();
      const mutedCrossing = data.tripwire_alert_muted || data.attributes?.tripwire_alert_muted;
      const isSnoozed = data.snoozed;
      if (data.action === "add_event" && data.event_id && data.notify !== false && !mutedCrossing && !isSnoozed && !chimedEventIdsRef.current.has(data.event_id)) {
        chimedEventIdsRef.current.add(data.event_id);
        if (chimedEventIdsRef.current.size > 200) {
          chimedEventIdsRef.current.delete(chimedEventIdsRef.current.values().next().value);
        }
        playAlertChime(data.severity || "medium");
      }
    }
  });

  return (
    <aside className="overview-sidebar" style={{
      width: collapsed ? "68px" : "var(--sidebar-width)",
      height: "100vh",
      position: "fixed",
      top: 0,
      left: 0,
      background: "var(--bg-sidebar)",
      borderRight: "1px solid var(--border-primary)",
      display: "flex",
      flexDirection: "column",
      zIndex: 100,
      overflow: "hidden",
      transition: "width 0.25s cubic-bezier(0.4, 0, 0.2, 1)",
    }}>
      {/* Header & Logo */}
      <div style={{
        padding: collapsed ? "12px 6px 8px" : "var(--space-md) var(--space-md)",
        display: "flex",
        flexDirection: collapsed ? "column" : "row",
        alignItems: "center",
        justifyContent: collapsed ? "center" : "space-between",
        gap: collapsed ? "8px" : "var(--space-sm)",
        borderBottom: "1px solid",
        borderColor: "var(--border-primary)",
        minHeight: "var(--topbar-height)",
      }}>
        <button type="button" className="sidebar-logo-toggle" onClick={toggleCollapsed}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} aria-expanded={!collapsed}>
          <img src="/scanalitix-icon.webp" alt="" width="34" height="34" />
          {!collapsed && <span>SCANALITIX<small>EDGE AI</small></span>}
        </button>
      </div>

      {/* Navigation */}
      <nav style={{
        flex: 1,
        padding: collapsed ? "var(--space-md) 6px" : "var(--space-lg) var(--space-md)",
        display: "flex",
        flexDirection: "column",
        gap: "var(--space-xs)",
      }}>
        {NAV_ITEMS.map(item => {
          const isActive = location.pathname === item.path;
          const Icon = item.icon;
          return (
            <NavLink
              key={item.path}
              to={item.path}
              aria-label={item.label}
              title={collapsed ? item.label : undefined}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: collapsed ? "center" : "flex-start",
                gap: "var(--space-md)",
                padding: collapsed ? "10px 0" : "var(--space-sm) var(--space-md)",
                borderRadius: "var(--radius-md)",
                fontSize: "var(--font-base)",
                fontWeight: isActive ? 600 : 400,
                color: isActive ? "var(--accent-blue)" : "var(--text-muted)",
                background: isActive ? "var(--accent-blue-glow)" : "transparent",
                textDecoration: "none",
                transition: "all var(--transition-fast)",
                position: "relative",
              }}
              onMouseEnter={e => { if (!isActive) { e.currentTarget.style.background = "var(--bg-surface-hover)"; e.currentTarget.style.color = "var(--text-primary)"; }}}
              onMouseLeave={e => { if (!isActive) { e.currentTarget.style.background = "transparent"; e.currentTarget.style.color = "var(--text-muted)"; }}}
            >
              {isActive && (
                <div style={{
                  position: "absolute", left: -6, top: "50%", transform: "translateY(-50%)",
                  width: 3, height: 20, borderRadius: "0 3px 3px 0", background: "var(--accent-blue)",
                }} />
              )}
              <Icon />
              {!collapsed && <div className="workspace-nav-label" style={{ flex: 1, whiteSpace: "nowrap" }}>{item.label}</div>}

              {item.path === "/events" && unreadCount > 0 && (
                <div style={{
                  background: "var(--accent-red)",
                  color: "#fff",
                  fontSize: collapsed ? "8px" : "10px",
                  fontWeight: 700,
                  padding: collapsed ? "1px 4px" : "2px 6px",
                  borderRadius: "10px",
                  lineHeight: 1,
                  boxShadow: "0 0 8px rgba(239, 68, 68, 0.4)",
                  position: collapsed ? "absolute" : "static",
                  top: collapsed ? 4 : "auto",
                  right: collapsed ? 6 : "auto",
                }}>
                  {unreadCount > 99 ? "99+" : unreadCount}
                </div>
              )}
            </NavLink>
          );
        })}
      </nav>

      {/* Bottom System Status */}
      <SystemStatusFooter collapsed={collapsed} />
    </aside>
  );
}

function SystemStatusFooter({ collapsed }) {
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    const fetchMetrics = () => {
      fetch("/api/v1/system/metrics")
        .then(r => r.json())
        .then(setMetrics)
        .catch(() => {});
    };
    fetchMetrics();
    const id = setInterval(fetchMetrics, 5000);
    return () => clearInterval(id);
  }, []);

  if (collapsed) {
    const cpuVal = metrics ? Math.round(metrics.cpu_percent) : 0;
    const ramVal = metrics ? Math.round(metrics.memory_percent) : 0;
    const cpuColor = cpuVal > 80 ? "var(--accent-red)" : cpuVal > 60 ? "var(--accent-yellow)" : "var(--accent-blue)";

    return (
      <div
        style={{
          padding: "10px 4px",
          borderTop: "1px solid var(--border-subtle)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 6,
          background: "var(--bg-surface-raised)",
        }}
        title={`SYSTEM STATUS\nCPU: ${cpuVal}%\nRAM: ${ramVal}%\nDisk: ${metrics ? Math.round(metrics.disk_percent) : 0}%\n${metrics?.hailo_chip || "Hailo NPU"}: Hardware Accelerated`}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 3 }}>
          <span className="live-dot" style={{ width: 6, height: 6 }} />
          <span style={{ fontSize: "8px", fontWeight: 800, color: "var(--accent-green)", letterSpacing: "0.05em" }}>LIVE</span>
        </div>

        {metrics && (
          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4, width: "100%" }}>
            {/* CPU Badge */}
            <div
              style={{
                width: "90%",
                maxWidth: 58,
                background: "var(--bg-surface)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "4px",
                padding: "2px 2px",
                textAlign: "center",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                boxShadow: "0 1px 3px rgba(0,0,0,0.3)",
              }}
            >
              <span style={{ fontSize: "7.5px", color: "var(--text-muted)", fontWeight: 700, lineHeight: 1 }}>CPU</span>
              <span style={{ fontSize: "9.5px", fontWeight: 800, color: cpuColor, lineHeight: 1.2 }}>{cpuVal}%</span>
            </div>

            {/* RAM Badge */}
            <div
              style={{
                width: "90%",
                maxWidth: 58,
                background: "var(--bg-surface)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "4px",
                padding: "2px 2px",
                textAlign: "center",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                boxShadow: "0 1px 3px rgba(0,0,0,0.3)",
              }}
            >
              <span style={{ fontSize: "7.5px", color: "var(--text-muted)", fontWeight: 700, lineHeight: 1 }}>RAM</span>
              <span style={{ fontSize: "9.5px", fontWeight: 800, color: "var(--accent-cyan)", lineHeight: 1.2 }}>{ramVal}%</span>
            </div>

            {/* Hailo NPU Status */}
            <div
              style={{
                width: "90%",
                maxWidth: 58,
                background: "rgba(16, 185, 129, 0.12)",
                border: "1px solid rgba(16, 185, 129, 0.3)",
                borderRadius: "4px",
                padding: "2px 1px",
                textAlign: "center",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
              }}
              title={`${metrics?.hailo_chip || "Hailo NPU"} Hardware Accelerator Active`}
            >
              <span style={{ fontSize: "7.5px", color: "var(--accent-green)", fontWeight: 800, lineHeight: 1 }}>HAILO</span>
              <span style={{ fontSize: "8.5px", fontWeight: 700, color: "#10b981", lineHeight: 1.2 }}>NPU</span>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div style={{
      padding: "var(--space-md) var(--space-lg)",
      borderTop: "1px solid var(--border-subtle)",
      fontSize: "var(--font-xs)",
      color: "var(--text-muted)",
    }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "var(--space-sm)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)" }}>
          <span className="live-dot" style={{ width: 6, height: 6 }} />
          <span style={{ fontWeight: 600, color: "var(--accent-green)" }}>System Online</span>
        </div>
        <span className="chip chip--green" style={{ fontSize: "10px", padding: "1px 6px" }}>{metrics?.hailo_chip || "Hailo NPU"}</span>
      </div>
      {metrics && (
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <MiniBar label="CPU" value={metrics.cpu_percent} color="var(--accent-blue)" />
          <MiniBar label="RAM" value={metrics.memory_percent} color="var(--accent-cyan)" />
          <MiniBar label="Disk" value={metrics.disk_percent} color="var(--accent-purple)" />
        </div>
      )}
    </div>
  );
}

function MiniBar({ label, value, color }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
      <span style={{ width: 28, fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>{label}</span>
      <div style={{ flex: 1, height: 4, background: "var(--border-primary)", borderRadius: "var(--radius-full)", overflow: "hidden" }}>
        <div style={{
          height: "100%", width: `${Math.min(value, 100)}%`, background: color,
          borderRadius: "var(--radius-full)", transition: "width 1s ease",
        }} />
      </div>
      <span style={{ width: 30, textAlign: "right", fontSize: "var(--font-xs)", fontWeight: 500, color: value > 85 ? "var(--accent-red)" : "var(--text-secondary)" }}>
        {Math.round(value)}%
      </span>
    </div>
  );
}

const clampSessionMinutes = (value) => {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed <= UNSET_AUTO_LOGOUT_MIN) return DEFAULT_SESSION_TIMEOUT_MIN;
  return Math.min(MAX_SESSION_TIMEOUT_MIN, Math.max(MIN_SESSION_TIMEOUT_MIN, Math.round(parsed)));
};

function TopBar({ onLogout, autoLogoutMinutes, overviewHealth, workspaceTheme, onThemeChange }) {
  const location = useLocation();
  const [acceleratorOpen, setAcceleratorOpen] = useState(false);
  const accelerator = overviewHealth?.hailo;
  const pageTitle = NAV_ITEMS.find(n => n.path === location.pathname)?.label || "Dashboard";
  const [soundMuted, setSoundMuted] = useState(() => localStorage.getItem(STORAGE_KEY_ALERT_SOUND_MUTED) === "true");
  const { connected: wsConnected } = useWebSocket();
  const [remainingMs, setRemainingMs] = useState(null);
  const [extendedFeedback, setExtendedFeedback] = useState(false);

  const extendSession = useCallback(() => {
    const mins = autoLogoutMinutes && autoLogoutMinutes > UNSET_AUTO_LOGOUT_MIN ? autoLogoutMinutes : DEFAULT_SESSION_TIMEOUT_MIN;
    const newExpiry = Date.now() + mins * 60 * 1000;
    localStorage.setItem(STORAGE_KEY_SESSION_EXPIRY_TS, String(newExpiry));
    localStorage.setItem(STORAGE_KEY_LAST_ACTIVITY_TS, String(Date.now()));
    setRemainingMs(mins * 60 * 1000);
    setExtendedFeedback(true);
    setTimeout(() => setExtendedFeedback(false), 2000);
    window.dispatchEvent(new CustomEvent("session_extended", { detail: { expiry: newExpiry } }));
  }, [autoLogoutMinutes]);

  // Steady countdown of remaining session time (inside the dashboard).
  // Counts down continuously without resetting on mouse movement!
  useEffect(() => {
    if (!autoLogoutMinutes || autoLogoutMinutes <= UNSET_AUTO_LOGOUT_MIN) {
      setRemainingMs(null);
      return;
    }
    const mins = autoLogoutMinutes;
    const tick = () => {
      let expiry = Number(localStorage.getItem(STORAGE_KEY_SESSION_EXPIRY_TS));
      if (!Number.isFinite(expiry) || expiry <= 0) {
        expiry = Date.now() + mins * 60 * 1000;
        localStorage.setItem(STORAGE_KEY_SESSION_EXPIRY_TS, String(expiry));
      }
      const rem = expiry - Date.now();
      if (rem <= 0) {
        setRemainingMs(0);
        onLogout("Your session has expired. Please sign in again.");
      } else {
        setRemainingMs(rem);
      }
    };
    tick();
    const id = setInterval(tick, 1000);
    const handleExtended = () => tick();
    window.addEventListener("session_extended", handleExtended);
    return () => {
      clearInterval(id);
      window.removeEventListener("session_extended", handleExtended);
    };
  }, [autoLogoutMinutes, onLogout]);

  const urgent = remainingMs !== null && remainingMs < 5 * 60 * 1000;
  const remainingMin = remainingMs == null ? null : Math.floor(remainingMs / 60000);
  const remainingSec = remainingMs == null ? null : Math.floor((remainingMs % 60000) / 1000);

  const toggleSound = () => {
    setSoundMuted(prev => {
      const next = !prev;
      localStorage.setItem(STORAGE_KEY_ALERT_SOUND_MUTED, String(next));
      if (!next) {
        setTimeout(() => playAlertChime(), 50);
      }
      return next;
    });
  };

  return (
    <header className="overview-topbar" style={{
      height: "var(--topbar-height)",
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      padding: "0 var(--space-xl)",
      borderBottom: "1px solid",
      borderColor: "var(--border-primary)",
      background: "var(--bg-secondary)",
      backdropFilter: "blur(14px)",
      position: "sticky",
      top: 0,
      zIndex: 50,
    }}>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--space-md)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
          <div style={{ width: 8, height: 22, background: "var(--accent-blue)", borderRadius: 3 }} />
          <div style={{ lineHeight: 1.1 }}>
            <div style={{ fontSize: "var(--font-xl)", fontWeight: 700, color: "var(--text-primary)", margin: 0, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
              {location.pathname === "/" ? SITE_NAME : pageTitle}
            </div>
            {location.pathname !== "/" && (
            <div style={{ fontSize: "var(--font-xs)", fontWeight: 500, color: "var(--text-muted)", letterSpacing: "0.05em", textTransform: "uppercase" }}>
              {SITE_NAME}
            </div>
            )}
          </div>
        </div>
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: "var(--space-md)" }}>
        <div
          style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)" }}
          title={wsConnected ? "Live event connection is active" : "Live event connection is reconnecting — data may be delayed"}
        >
          <span className="live-dot" style={{ background: wsConnected ? undefined : "var(--accent-yellow)" }} />
          <span style={{ fontSize: "var(--font-sm)", color: wsConnected ? "var(--text-secondary)" : "var(--accent-yellow)" }}>
            {wsConnected ? "Connected" : "Reconnecting…"}
          </span>
        </div>

        {location.pathname === "/" && <button type="button" className="btn btn-ghost btn-sm overview-accelerator"
          onClick={() => setAcceleratorOpen(true)}>
          {accelerator?.board || accelerator?.architecture || "AI accelerator"}
          {accelerator?.utilization_percent != null ? ` · ${Math.round(accelerator.utilization_percent)}%` : ""}
        </button>}
        {location.pathname === "/" && acceleratorOpen && <DashboardDialog title="AI accelerator" light
          onClose={() => setAcceleratorOpen(false)}>
          <dl className="dashboard-values">
            <div><dt>Device</dt><dd>{accelerator?.board || accelerator?.architecture || "—"}</dd></div>
            <div><dt>Status</dt><dd>{accelerator ? (accelerator.active ? "Online" : "Inactive") : "—"}</dd></div>
            <div><dt>Utilization</dt><dd>{accelerator?.utilization_percent != null ? `${accelerator.utilization_percent}%` : "—"}</dd></div>
            <div><dt>Latency</dt><dd>{accelerator?.latency_ms != null ? `${accelerator.latency_ms} ms` : "—"}</dd></div>
            <div><dt>AI throughput</dt><dd>{accelerator?.fps != null ? `${accelerator.fps} FPS` : "—"}</dd></div>
            <div><dt>Frames processed</dt><dd>{accelerator?.frames_processed?.toLocaleString() ?? "—"}</dd></div>
          </dl>
          <h3>Selected models ({overviewHealth?.selected_models?.length ?? Object.keys(overviewHealth?.models || {}).length})</h3>
          <dl className="dashboard-values">{(overviewHealth?.selected_models || Object.keys(overviewHealth?.models || {})).map(id => {
            const model = overviewHealth?.models?.[id];
            return <div key={id}><dt>{id.replaceAll("_", " ")}</dt><dd>{id === "door_state" ? "Camera rule" : model?.cpu_failover_active ? "CPU failover" : model?.error ? "Unavailable" : model?.backend?.toUpperCase() || "Not loaded"}</dd></div>;
          })}</dl>
        </DashboardDialog>}

        <select className="form-select workspace-theme-toggle" aria-label="Appearance"
          value={workspaceTheme} onChange={event => onThemeChange(event.target.value)}>
          <option value="system">System theme</option>
          <option value="light">Light mode</option>
          <option value="dark">Dark mode</option>
        </select>
        {/* Audio Alert Chime Mute/Unmute Toggle Button */}
        <button
          onClick={toggleSound}
          className="btn btn-ghost btn-sm"
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
            color: soundMuted ? "var(--text-muted)" : "var(--accent-amber)",
            border: `1px solid ${soundMuted ? "var(--border-subtle)" : "rgba(240, 179, 0, 0.5)"}`,
            background: soundMuted ? "rgba(255, 255, 255, 0.03)" : "rgba(240, 179, 0, 0.12)",
            padding: "4px 10px",
            borderRadius: "var(--radius-md)",
            fontSize: "12px",
            fontWeight: 600,
            cursor: "pointer",
            transition: "all var(--transition-fast)",
          }}
          title={soundMuted ? "Alert sound is MUTED. Click to turn ON dual-tone audio chime (587Hz/880Hz)." : "Alert sound is ON. Click to mute audio chime."}
        >
          <span style={{ fontSize: "14px" }}>{soundMuted ? "🔕" : "🔔"}</span>
          <span>{soundMuted ? "Sound Off" : "Sound On"}</span>
        </button>

        {autoLogoutMinutes > UNSET_AUTO_LOGOUT_MIN && (
          <div
            onClick={extendSession}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 8,
              padding: "4px 12px",
              borderRadius: "var(--radius-md)",
              border: `1px solid ${urgent ? "rgba(239, 68, 68, 0.45)" : "var(--border-subtle)"}`,
              background: urgent ? "var(--accent-red-glow)" : "var(--bg-surface-raised)",
              color: urgent ? "var(--accent-red)" : "var(--text-secondary)",
              fontSize: "12px",
              fontWeight: 600,
              boxShadow: urgent ? "0 0 10px rgba(239, 68, 68, 0.3)" : "none",
              cursor: "pointer",
              userSelect: "none",
              transition: "all var(--transition-fast)",
            }}
            title={`Session active: expires in ${remainingMin ?? autoLogoutMinutes}m ${remainingSec ?? 0}s. Click to extend session (+${autoLogoutMinutes}m).`}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" style={{ color: urgent ? "var(--accent-red)" : "var(--accent-blue)" }}>
                <circle cx="12" cy="12" r="10" />
                <polyline points="12 6 12 12 16 14" />
              </svg>
              <span style={{ fontSize: "11px", fontWeight: 700, letterSpacing: "0.04em", textTransform: "uppercase", opacity: 0.85 }}>
                {urgent ? "Logout in" : "Session protection"}
              </span>
            </span>
            <span style={{
              fontFamily: "monospace",
              fontSize: "13px",
              fontWeight: 800,
              color: urgent ? "var(--accent-red)" : "var(--text-primary)",
              fontVariantNumeric: "tabular-nums",
              letterSpacing: "0.03em",
            }}>
              {remainingMs == null
                ? `${autoLogoutMinutes}m`
                : `${remainingMin}:${String(remainingSec).padStart(2, "0")}`}
            </span>
            <span
              style={{
                fontSize: "10px",
                fontWeight: 700,
                padding: "2px 6px",
                borderRadius: "3px",
                background: extendedFeedback ? "var(--accent-green)" : (urgent ? "rgba(239, 68, 68, 0.3)" : "rgba(255, 255, 255, 0.08)"),
                color: extendedFeedback ? "#fff" : (urgent ? "var(--accent-red)" : "var(--accent-blue)"),
                marginLeft: 2,
                transition: "all var(--transition-fast)",
              }}
              title="Click to extend session"
            >
              {extendedFeedback ? "✓ Extended" : "+Extend"}
            </span>
          </div>
        )}

        <button
          onClick={onLogout}
          className="btn btn-ghost btn-sm"
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
            color: "var(--accent-red)",
            border: "1px solid rgba(239, 68, 68, 0.3)",
            background: "rgba(239, 68, 68, 0.08)",
            padding: "4px 12px",
            borderRadius: "var(--radius-md)",
            fontWeight: 600,
            cursor: "pointer",
            transition: "all var(--transition-fast)",
          }}
          title="Logout of Scanalitix Edge AI"
        >
          <Icons.LogOut />
          <span>Logout</span>
        </button>
      </div>
    </header>
  );
}

export default function App() {
  const [overviewHealth, setOverviewHealth] = useState(null);
  const [workspaceTheme, setWorkspaceTheme] = useState(() => {
    const saved = localStorage.getItem("scanalitix_workspace_theme");
    return saved === "dark" || saved === "light" ? saved : "system";
  });

  useEffect(() => {
    const preference = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      document.documentElement.dataset.theme = workspaceTheme === "system"
        ? (preference.matches ? "dark" : "light") : workspaceTheme;
    };
    apply();
    localStorage.setItem("scanalitix_workspace_theme", workspaceTheme);
    preference.addEventListener("change", apply);
    return () => preference.removeEventListener("change", apply);
  }, [workspaceTheme]);
  const [token, setToken] = useState(() => localStorage.getItem(STORAGE_KEY_TOKEN));
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem(STORAGE_KEY_SIDEBAR_COLLAPSED) === "true");
  const [autoLogoutMinutes, setAutoLogoutMinutes] = useState(DEFAULT_SESSION_TIMEOUT_MIN);
  const [logoutNotice, setLogoutNotice] = useState("");

  const toggleCollapsed = () => {
    setCollapsed(prev => {
      const n = !prev;
      localStorage.setItem(STORAGE_KEY_SIDEBAR_COLLAPSED, String(n));
      return n;
    });
  };

  const handleLogout = React.useCallback((reason = "", notifyServer = true) => {
    // Only ask the server to end the session when one is still open. A repeated
    // expiry notification must not re-issue logout requests forever.
    if (notifyServer && localStorage.getItem(STORAGE_KEY_TOKEN)) {
      fetch("/api/v1/auth/logout", { method: "POST", credentials: "include" }).catch(() => {});
    }
    localStorage.removeItem(STORAGE_KEY_TOKEN);
    localStorage.removeItem(STORAGE_KEY_SESSION_EXPIRY_TS);
    setToken(null);
    if (reason) {
      setLogoutNotice(reason);
    }
  }, []);

  useEffect(() => {
    const handleUnauthorized = () => {
      handleLogout("Your session has expired. Please sign in again.", false);
    };
    const handleAlertChime = () => playAlertChime();
    window.addEventListener(UNAUTH_EVENT_NAME, handleUnauthorized);
    window.addEventListener(PLAY_ALERT_EVENT_NAME, handleAlertChime);
    return () => {
      window.removeEventListener(UNAUTH_EVENT_NAME, handleUnauthorized);
      window.removeEventListener(PLAY_ALERT_EVENT_NAME, handleAlertChime);
    };
  }, [handleLogout]);

  // Load configured auto-logout minutes
  useEffect(() => {
    if (!token) return;
    const fetchSessionTimeout = () => {
      fetch("/api/v1/config", {
        headers: { Authorization: `Bearer ${token}` },
        credentials: "include",
      })
        .then(r => r.ok ? r.json() : null)
        .then(data => {
          if (data?.session?.auto_logout_minutes) {
            setAutoLogoutMinutes(clampSessionMinutes(data.session.auto_logout_minutes));
          }
        })
        .catch(() => {});
    };
    fetchSessionTimeout();
    window.addEventListener(CONFIG_UPDATED_EVENT_NAME, fetchSessionTimeout);
    return () => window.removeEventListener(CONFIG_UPDATED_EVENT_NAME, fetchSessionTimeout);
  }, [token]);

  // Inactivity auto-logout tracking
  useEffect(() => {
    if (!token || !autoLogoutMinutes || autoLogoutMinutes <= UNSET_AUTO_LOGOUT_MIN) return;

    const storedActivity = Number(localStorage.getItem(STORAGE_KEY_LAST_ACTIVITY_TS));
    let lastActivity = Number.isFinite(storedActivity) && storedActivity > 0 ? storedActivity : Date.now();
    const markActivity = () => {
      lastActivity = Date.now();
      localStorage.setItem(STORAGE_KEY_LAST_ACTIVITY_TS, String(lastActivity));
    };

    const activityEvents = ["mousemove", "mousedown", "keydown", "touchstart", "scroll", "click"];
    activityEvents.forEach(evt => window.addEventListener(evt, markActivity, { passive: true }));

    const checkInterval = setInterval(() => {
      const elapsed = Date.now() - lastActivity;
      const limitMs = autoLogoutMinutes * 60 * 1000;
      if (elapsed >= limitMs) {
        clearInterval(checkInterval);
        handleLogout(`Session auto-logged out due to ${autoLogoutMinutes} minutes of inactivity.`);
      }
    }, INACTIVITY_CHECK_INTERVAL_MS);

    return () => {
      clearInterval(checkInterval);
      activityEvents.forEach(evt => window.removeEventListener(evt, markActivity));
    };
  }, [token, autoLogoutMinutes, handleLogout]);

  useEffect(() => {
    if (!token) return;

    let controller;
    const verify = () => {
      if (controller) return;
      controller = new AbortController();
      const timeoutId = setTimeout(() => controller?.abort(), SESSION_VERIFY_TIMEOUT_MS);
      fetch("/api/v1/auth/verify", { signal: controller.signal })
      .then(res => {
        if (res.status === 401 && localStorage.getItem(STORAGE_KEY_TOKEN) === token) {
          handleLogout("Session validation failed. Please sign in again.", false);
        } else if (res.ok) {
          return res.json();
        }
      })
      .then(data => {
        if (data?.auto_logout_minutes) {
          setAutoLogoutMinutes(clampSessionMinutes(data.auto_logout_minutes));
        }
      })
      .catch((err) => {
        console.warn("Auth verification check:", err.name);
      })
      .finally(() => {
        clearTimeout(timeoutId);
        controller = null;
      });
    };
    verify();
    const timer = setInterval(verify, 10000);
    window.addEventListener("focus", verify);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", verify);
      controller?.abort();
    };
  }, [token, handleLogout]);

  if (!token) {
    return <Login onLogin={(t) => { setLogoutNotice(""); setToken(t); }} notice={logoutNotice} />;
  }

  return (
    <WebSocketProvider>
      <PiPProvider>
        <Router>
        <div className="workspace-density" style={{ display: "flex", minHeight: "100vh" }}>
          <Sidebar collapsed={collapsed} toggleCollapsed={toggleCollapsed} />
          <div className="workspace-content" style={{
            marginLeft: collapsed ? "68px" : "var(--sidebar-width)",
            flex: 1,
            display: "flex",
            flexDirection: "column",
            transition: "margin-left 0.25s cubic-bezier(0.4, 0, 0.2, 1)",
            minWidth: 0,
          }}>
            <TopBar onLogout={() => handleLogout()} autoLogoutMinutes={autoLogoutMinutes} overviewHealth={overviewHealth}
              workspaceTheme={workspaceTheme} onThemeChange={setWorkspaceTheme} />
            <main style={{ flex: 1, padding: "10px 14px", overflow: "auto", minWidth: 0 }}>
              <ErrorBoundary>
                <Suspense fallback={<div className="spinner" style={{ margin: "var(--space-2xl) auto" }} />}>
                  <Routes>
                    <Route path="/" element={<Overview health={overviewHealth} setHealth={setOverviewHealth} />} />
                    <Route path="/cameras" element={<LiveCameras />} />
                    <Route path="/ai-analytics" element={<AIAnalytics />} />
                    <Route path="/events" element={<Events />} />
                    <Route path="/snapshots" element={<Snapshots />} />
                    <Route path="/people" element={<People />} />
                    <Route path="/settings" element={<Settings />} />
                  </Routes>
                </Suspense>
              </ErrorBoundary>
            </main>
            <div className="lcs-powered">Powered by {SITE_NAME}</div>
          </div>
        </div>
        <FloatingPiP />
      </Router>
    </PiPProvider>
  </WebSocketProvider>
  );
}
