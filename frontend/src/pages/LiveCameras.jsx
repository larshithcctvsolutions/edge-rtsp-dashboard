import React, { useState, useEffect, useRef, useCallback } from "react";
import { Link } from "react-router-dom";
import { usePiP } from "../context/pip";
import { useWebSocketEvent } from "../hooks/useWebSocket";
import CameraAIConfigModal from "../components/CameraAIConfigModal";

function FullscreenIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/>
    </svg>
  );
}

function PiPIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="2" y="3" width="20" height="14" rx="2"/><rect x="11" y="9" width="9" height="6" rx="1"/>
    </svg>
  );
}

function CameraCard({ cam, isPlaying, onTogglePlay, onOpenAIConfig }) {
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [streamMode, setStreamMode] = useState("direct");
  const [previewError, setPreviewError] = useState(false);
  const [previewTimestamp, setPreviewTimestamp] = useState(() => Date.now());
  const containerRef = useRef(null);
  const { togglePip, pipCamera } = usePiP();

  const isPiP = pipCamera && pipCamera.id === cam.id;
  const effectiveStreamMode = streamMode;

  const toggleFullscreen = () => {
    if (!isFullscreen) {
      containerRef.current?.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  };

  useEffect(() => {
    const handler = () => setIsFullscreen(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", handler);
    return () => document.removeEventListener("fullscreenchange", handler);
  }, []);

  const refreshPreview = (e) => {
    e?.stopPropagation();
    setPreviewError(false);
    setPreviewTimestamp(Date.now());
  };

  return (
    <div
      ref={containerRef}
      className="glass-card camera-wall-card"
      style={{
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        animation: "fade-in 0.4s ease both",
        border: isPlaying ? "1px solid rgba(59, 130, 246, 0.4)" : "1px solid var(--border-primary)",
        boxShadow: isPlaying ? "0 8px 24px rgba(59, 130, 246, 0.15)" : "none",
        transition: "border-color 0.2s ease, box-shadow 0.2s ease",
      }}
    >
      {/* Camera Header */}
      <div style={{
        display: "flex",
        justifyContent: "space-between",
        alignItems: "center",
        padding: "6px 10px",
        borderBottom: "1px solid var(--border-subtle)",
        background: isPlaying ? "var(--bg-surface-raised)" : "transparent",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className={cam.enabled ? (isPlaying ? "live-dot" : "live-dot live-dot--green") : "live-dot live-dot--offline"} />
          <div>
            <div style={{ fontSize: "12.5px", fontWeight: 600, color: "var(--text-primary)" }}>
              {cam.name}
            </div>
            <div style={{ fontSize: "10px", color: "var(--text-muted)" }}>
              {cam.id} • {cam.processing_fps || 12} FPS AI
              {cam.selected_model_ids && ` • ${cam.selected_model_ids.length} models selected`}
              {" • "}{isPlaying ? "Streaming" : "Standby (CPU Saver)"}
            </div>
          </div>
        </div>

        <div style={{
          display: "flex",
          alignItems: "center",
          gap: "4px",
          flexWrap: "wrap",
          justifyContent: "flex-end",
          rowGap: "4px",
        }}>
          {isPlaying ? (
            <>
              <span className="chip chip--green" style={{ fontSize: "9px", padding: "2px 6px", flexShrink: 0 }}>
                ● LIVE
              </span>
              <span className="chip chip--cyan" style={{ fontSize: "9px", padding: "2px 6px", flexShrink: 0 }} title="Ultra-low latency streaming engine">
                {effectiveStreamMode === "direct" ? "⚡ <150ms" : effectiveStreamMode === "webrtc" ? "🌐 <250ms" : "📺 <1.5s"}
              </span>
            </>
          ) : (
            <span className="chip chip--blue" style={{ fontSize: "9px", padding: "2px 6px", flexShrink: 0 }}>
              STANDBY
            </span>
          )}

          {cam.enabled && (
            <>
              {/* Play / Stop Toggle Button */}
              <button
                onClick={onTogglePlay}
                className={`btn btn-sm ${isPlaying ? "btn-secondary" : "btn-primary"}`}
                style={{
                  padding: "4px 8px",
                  fontSize: "11px",
                  fontWeight: 600,
                  display: "flex",
                  alignItems: "center",
                  gap: 4,
                  flexShrink: 0,
                }}
                title={isPlaying ? "Stop stream to save CPU" : "Start live stream"}
              >
                {isPlaying ? (
                  <>
                    <span style={{ fontSize: "10px" }}>⏹</span> Pause
                  </>
                ) : (
                  <>
                    <span style={{ fontSize: "10px" }}>▶</span> Live
                  </>
                )}
              </button>

              {/* Fullscreen Button - Priority Position */}
              <button
                onClick={toggleFullscreen}
                className="btn btn-ghost btn-sm"
                style={{
                  padding: "4px 8px",
                  minWidth: "unset",
                  color: "var(--accent-cyan)",
                  border: "1px solid rgba(6, 182, 212, 0.4)",
                  background: "rgba(6, 182, 212, 0.1)",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  flexShrink: 0,
                }}
                title="Expand camera to full screen"
              >
                <FullscreenIcon />
              </button>

              {/* Picture in Picture Button */}
              <button
                onClick={() => togglePip(cam)}
                className={`btn btn-ghost btn-sm ${isPiP ? "btn-active" : ""}`}
                style={{
                  padding: "4px 6px",
                  minWidth: "unset",
                  color: isPiP ? "var(--accent-purple)" : "inherit",
                  flexShrink: 0,
                }}
                title={isPiP ? "Close Picture-in-Picture" : "Pin Picture-in-Picture"}
              >
                <PiPIcon />
              </button>

              {/* Stream Mode Switcher: Direct, WebRTC, and HLS */}
              {isPlaying && (
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  background: "var(--bg-surface)",
                  borderRadius: "var(--radius-sm)",
                  padding: "2px",
                  border: "1px solid var(--border-subtle)",
                  flexShrink: 0,
                  gap: "1px",
                }}>
                  <button
                    onClick={() => setStreamMode("direct")}
                    style={{
                      padding: "2px 5px",
                      fontSize: "10px",
                      fontWeight: 600,
                      borderRadius: "var(--radius-xs)",
                      border: "none",
                      background: streamMode === "direct" ? "var(--accent-blue)" : "transparent",
                      color: streamMode === "direct" ? "#fff" : "var(--text-muted)",
                      cursor: "pointer",
                    }}
                    title="Direct universal stream (decoded MJPEG, works on all browsers and codecs)"
                  >
                    ⚡ Direct
                  </button>
                  <button
                    onClick={() => setStreamMode("webrtc")}
                    style={{
                      padding: "2px 5px",
                      fontSize: "10px",
                      fontWeight: 600,
                      borderRadius: "var(--radius-xs)",
                      border: "none",
                      background: streamMode === "webrtc" ? "var(--accent-blue)" : "transparent",
                      color: streamMode === "webrtc" ? "#fff" : "var(--text-muted)",
                      cursor: "pointer",
                    }}
                    title="MediaMTX WebRTC sub-second stream (:8889)"
                  >
                    🌐 WebRTC
                  </button>
                  <button
                    onClick={() => setStreamMode("hls")}
                    style={{
                      padding: "2px 5px",
                      fontSize: "10px",
                      fontWeight: 600,
                      borderRadius: "var(--radius-xs)",
                      border: "none",
                      background: streamMode === "hls" ? "var(--accent-blue)" : "transparent",
                      color: streamMode === "hls" ? "#fff" : "var(--text-muted)",
                      cursor: "pointer",
                    }}
                    title="MediaMTX Low-Latency HLS stream (:8888)"
                  >
                    📺 HLS
                  </button>
                </div>
              )}

              {/* AI & ROI Editor Button */}
              <button
                onClick={(e) => { e.stopPropagation(); onOpenAIConfig?.(); }}
                className="btn btn-ghost btn-sm"
                style={{
                  padding: "4px 8px",
                  fontSize: "11px",
                  fontWeight: 600,
                  display: "flex",
                  alignItems: "center",
                  gap: 4,
                  background: "rgba(168, 85, 247, 0.18)",
                  color: "var(--accent-purple)",
                  border: "1px solid rgba(168, 85, 247, 0.35)",
                  flexShrink: 0,
                }}
                title="Configure AI Models, Visual ROI Polygon & Monitoring Hours for this camera"
              >
                <span>⚙️</span> Rules
              </button>
            </>
          )}
        </div>
      </div>

      {/* Video Feed Area */}
      <div
        className="camera-wall-feed"
        onDoubleClick={toggleFullscreen}
        style={{
          position: "relative",
          width: "100%",
          paddingTop: "56.25%", /* 16:9 aspect ratio */
          background: "#0a0a12",
          overflow: "hidden",
          cursor: isPlaying ? "pointer" : "default",
        }}
        title={isPlaying ? "Double click for Fullscreen" : undefined}
      >
        {!cam.enabled ? (
          <div style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            flexDirection: "column",
            gap: "var(--space-md)",
            color: "var(--text-muted)",
          }}>
            <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" opacity="0.3">
              <path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/>
              <line x1="1" y1="1" x2="23" y2="23" stroke="currentColor" strokeWidth="2"/>
            </svg>
            <span style={{ fontSize: "var(--font-sm)" }}>Camera Disabled in Config</span>
          </div>
        ) : isPlaying ? (
          effectiveStreamMode === "direct" ? (
            /* Universal Direct Stream (decoded pipeline MJPEG - works with H.264 & H.265 in all browsers) */
            <img
              src={`/api/v1/cameras/${encodeURIComponent(cam.id)}/stream`}
              alt={cam.name}
              style={{
                position: "absolute",
                top: 0,
                left: 0,
                width: "100%",
                height: "100%",
                objectFit: "contain",
                background: "#000",
              }}
            />
          ) : (
            /* MediaMTX WebRTC or HLS Stream (via authenticated reverse proxy) */
            <>
              <iframe
                src={`/api/v1/media/${effectiveStreamMode === "hls" ? "hls" : "webrtc"}/${encodeURIComponent(cam.id)}/`}
                title={cam.name}
                style={{
                  position: "absolute",
                  top: 0,
                  left: 0,
                  width: "100%",
                  height: "100%",
                  border: "none",
                }}
                onError={() => setStreamMode("direct")}
                allowFullScreen
              />
              {/* Fallback bar if WebRTC/HLS has network or port blocks */}
              <div style={{
                position: "absolute",
                bottom: 8,
                left: 8,
                zIndex: 6,
                display: "flex",
                alignItems: "center",
                gap: 6,
                background: "rgba(10, 15, 29, 0.75)",
                padding: "3px 8px",
                borderRadius: "var(--radius-xs)",
                backdropFilter: "blur(6px)",
                border: "1px solid rgba(255, 255, 255, 0.08)",
              }}>
                <span style={{ fontSize: "10px", color: "var(--text-muted)" }}>
                  {streamMode === "hls" ? "📺 HLS (Proxy)" : "🌐 WebRTC (Proxy)"}
                </span>
                <button
                  onClick={(e) => { e.stopPropagation(); setStreamMode("direct"); }}
                  style={{
                    fontSize: "10px",
                    padding: "1px 6px",
                    background: "rgba(59, 130, 246, 0.25)",
                    color: "var(--accent-blue)",
                    border: "1px solid rgba(59, 130, 246, 0.4)",
                    borderRadius: "var(--radius-xs)",
                    cursor: "pointer",
                    fontWeight: 600,
                  }}
                  title="If stream is not connecting or blocked, switch to Direct stream"
                >
                  ⚡ Direct Fallback
                </button>
              </div>
              {effectiveStreamMode === "webrtc" && (
                <div style={{
                  position: "absolute",
                  bottom: 8,
                  left: 8,
                  right: 8,
                  background: "rgba(185, 28, 28, 0.9)",
                  backdropFilter: "blur(6px)",
                  color: "#fff",
                  padding: "6px 10px",
                  borderRadius: "var(--radius-sm)",
                  fontSize: "11px",
                  zIndex: 10,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                }}>
                  <span>⚠️ H.265/HEVC cameras require Direct mode in browsers that only support H.264 WebRTC.</span>
                  <button
                    onClick={() => setStreamMode("direct")}
                    style={{
                      padding: "2px 8px",
                      fontSize: "10px",
                      fontWeight: 700,
                      background: "#fff",
                      color: "#b91c1c",
                      border: "none",
                      borderRadius: "var(--radius-xs)",
                      cursor: "pointer",
                      whiteSpace: "nowrap",
                    }}
                  >
                    Switch to ⚡ Direct Live
                  </button>
                </div>
              )}

              {/* In-Video Quick Fullscreen Button (Always accessible) */}
              <button
                type="button"
                onClick={(e) => { e.stopPropagation(); toggleFullscreen(); }}
                style={{
                  position: "absolute",
                  bottom: 8,
                  right: 8,
                  zIndex: 15,
                  display: "flex",
                  alignItems: "center",
                  gap: 4,
                  background: "rgba(10, 15, 30, 0.8)",
                  backdropFilter: "blur(6px)",
                  padding: "4px 8px",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid rgba(6, 182, 212, 0.4)",
                  color: "#38bdf8",
                  cursor: "pointer",
                  fontSize: "11px",
                  fontWeight: 600,
                  boxShadow: "0 2px 8px rgba(0,0,0,0.5)",
                }}
                title="Expand to Fullscreen (Double click video also works)"
              >
                <FullscreenIcon />
                <span>Fullscreen</span>
              </button>
            </>
          )
        ) : (
          /* On-Demand Standby Mode (Static Preview + Live Play Overlay) */
          <div
            style={{
              position: "absolute",
              inset: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              background: "#090a10",
              cursor: "pointer",
            }}
            onClick={onTogglePlay}
          >
            {/* Background static preview frame */}
            {!previewError ? (
              <img
                src={`/api/v1/cameras/${cam.id}/frame?t=${previewTimestamp}`}
                alt={`${cam.name} preview`}
                onError={() => setPreviewError(true)}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  filter: "brightness(0.55)",
                  transition: "filter 0.2s ease",
                }}
              />
            ) : (
              <div style={{
                position: "absolute",
                inset: 0,
                background: "linear-gradient(135deg, #0f172a, #020617)",
              }} />
            )}

            {/* Dark vignette overlay */}
            <div style={{
              position: "absolute",
              inset: 0,
              background: "radial-gradient(circle at center, rgba(0,0,0,0.3) 0%, rgba(0,0,0,0.8) 100%)",
            }} />

            {/* Play Button & Standby Prompt */}
            <div style={{
              position: "relative",
              zIndex: 2,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 8,
              textAlign: "center",
              padding: "10px",
            }}>
              <div
                style={{
                  width: 38,
                  height: 38,
                  borderRadius: "50%",
                  background: "linear-gradient(135deg, var(--accent-blue), var(--accent-cyan))",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  boxShadow: "0 0 16px rgba(59, 130, 246, 0.6)",
                  transition: "transform 0.2s ease, box-shadow 0.2s ease",
                }}
                onMouseEnter={e => {
                  e.currentTarget.style.transform = "scale(1.1)";
                  e.currentTarget.style.boxShadow = "0 0 24px rgba(59, 130, 246, 0.9)";
                }}
                onMouseLeave={e => {
                  e.currentTarget.style.transform = "scale(1)";
                  e.currentTarget.style.boxShadow = "0 0 16px rgba(59, 130, 246, 0.6)";
                }}
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="white" style={{ marginLeft: 2 }}>
                  <polygon points="5 3 19 12 5 21 5 3"/>
                </svg>
              </div>

              <div>
                <div style={{ fontSize: "11px", fontWeight: 700, color: "#fff" }}>
                  Start Live View
                </div>
                <div style={{ fontSize: "9px", color: "var(--text-muted)", marginTop: 1 }}>
                  Click to stream live
                </div>
              </div>
            </div>

            {/* Refresh Snapshot button in corner */}
            <button
              onClick={refreshPreview}
              className="btn btn-ghost btn-sm"
              style={{
                position: "absolute",
                bottom: 8,
                right: 8,
                zIndex: 3,
                fontSize: "11px",
                padding: "3px 8px",
                background: "rgba(0, 0, 0, 0.6)",
                backdropFilter: "blur(6px)",
                borderRadius: "var(--radius-sm)",
                color: "var(--text-secondary)",
              }}
              title="Refresh static preview frame"
            >
              🔄 Refresh Preview
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

export default function LiveCameras() {
  const [cameras, setCameras] = useState([]);
  const [loading, setLoading] = useState(true);
  const [playingMap, setPlayingMap] = useState({});
  const [aiConfigModalCamId, setAiConfigModalCamId] = useState(null);
  const [layoutMode, setLayoutMode] = useState("auto");
  const wallRef = useRef(null);
  const [wallExpanded, setWallExpanded] = useState(false);
  const [wallPage, setWallPage] = useState(0);

  useEffect(() => {
    const syncFullscreen = () => {
      if (!document.fullscreenElement) setWallExpanded(false);
    };
    const escape = event => {
      if (event.key === "Escape") setWallExpanded(false);
    };
    document.addEventListener("fullscreenchange", syncFullscreen);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("fullscreenchange", syncFullscreen);
      document.removeEventListener("keydown", escape);
    };
  }, []);

  const wallPages = Math.max(1, Math.ceil(cameras.length / 4));
  const currentWallPage = Math.min(wallPage, wallPages - 1);
  const displayedCameras = wallExpanded
    ? cameras.slice(currentWallPage * 4, currentWallPage * 4 + 4)
    : cameras;

  function closeWall() {
    setWallExpanded(false);
    if (document.fullscreenElement === wallRef.current) document.exitFullscreen()?.catch(() => {});
  }

  const [diagnostics, setDiagnostics] = useState({});
  const [frameStatus, setFrameStatus] = useState({});

  useEffect(() => {
    const controller = new AbortController();
    const refresh = async () => {
      try {
        const response = await fetch("/api/v1/system/health", { signal: controller.signal });
        if (response.ok) {
          const health = await response.json();
          setDiagnostics(health.camera_model_diagnostics || {});
          setFrameStatus(health.camera_status || {});
        }
      } catch {
        // A transient health request failure leaves the camera controls usable.
      }
    };
    refresh();
    const timer = setInterval(refresh, 5000);
    return () => { clearInterval(timer); controller.abort(); };
  }, []);

  const fetchCameras = useCallback(() => {
    fetch("/api/v1/cameras")
      .then(r => r.ok ? r.json() : [])
      .then(data => {
        const list = Array.isArray(data) ? data : [];
        setCameras(list);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  useEffect(() => {
    fetchCameras();
    const onFocus = () => fetchCameras();
    const onVisibility = () => { if (!document.hidden) fetchCameras(); };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [fetchCameras]);

  useWebSocketEvent((data) => {
    if (data?.type === "cameras_updated" || data?.type === "camera_deleted") {
      fetchCameras();
    }
  });

  const togglePlay = (camId) => {
    setPlayingMap(prev => ({
      ...prev,
      [camId]: !prev[camId],
    }));
  };

  const startAll = () => {
    const updated = {};
    cameras.forEach(c => {
      if (c.enabled) updated[c.id] = true;
    });
    setPlayingMap(updated);
  };

  const stopAll = () => {
    setPlayingMap({});
  };

  const activeCount = Object.values(playingMap).filter(Boolean).length;
  const enabledCount = cameras.filter(c => c.enabled).length;

  if (loading) {
    return (
      <div style={{ display: "flex", alignItems: "center", justifyContent: "center", height: 300 }}>
        <div className="spinner" style={{ width: 32, height: 32 }} />
      </div>
    );
  }

  return (
    <div>
      {/* Top Banner & Control Toolbar */}
      <div
        className="glass-card"
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "8px 12px",
          marginBottom: "10px",
          flexWrap: "wrap",
          gap: "8px",
          background: "var(--bg-surface-raised)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{
            width: 28,
            height: 28,
            borderRadius: "var(--radius-sm)",
            background: "rgba(59, 130, 246, 0.15)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "var(--accent-blue)",
            fontSize: "14px",
          }}>
            ⚡
          </div>
          <div>
            <div style={{ fontSize: "12px", fontWeight: 600, color: "var(--text-primary)" }}>
              On-Demand Live View (CPU Saver Mode)
            </div>
            <div style={{ fontSize: "10.5px", color: "var(--text-muted)" }}>
              {activeCount} of {enabledCount} camera stream{activeCount !== 1 ? "s" : ""} active • AI detection & alerts run 24/7 in background
            </div>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
          {/* Grid Layout Switcher */}
          <div style={{
            display: "flex", alignItems: "center", gap: "2px",
            background: "rgba(0,0,0,0.35)", padding: "2px 4px",
            borderRadius: "var(--radius-sm)", border: "1px solid var(--border-subtle)"
          }}>
            {[
              { id: "auto", label: "Auto" },
              { id: "1x1", label: "1x1" },
              { id: "2x2", label: "2x2" },
              { id: "3x3", label: "3x3" },
            ].map(m => (
              <button
                key={m.id}
                type="button"
                className={`btn btn-xs ${layoutMode === m.id ? "btn-primary" : "btn-ghost"}`}
                style={{
                  fontSize: "10px", padding: "2px 7px", fontWeight: layoutMode === m.id ? 700 : 500,
                  height: "22px", minHeight: "unset"
                }}
                onClick={() => setLayoutMode(m.id)}
                title={`Switch to ${m.label} grid view`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <Link
            to="/settings"
            className="btn btn-secondary btn-sm"
            style={{ display: "flex", alignItems: "center", gap: 5, textDecoration: "none", fontSize: "11px", padding: "3px 8px" }}
          >
            <span>+</span> Add Camera
          </Link>
          {activeCount > 0 ? (
            <button
              onClick={stopAll}
              className="btn btn-secondary btn-sm"
              style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "11px", padding: "3px 8px" }}
            >
              <span>⏹</span> Stop All
            </button>
          ) : (
            <button
              onClick={startAll}
              className="btn btn-primary btn-sm"
              style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "11px", padding: "3px 8px" }}
            >
              <span>▶</span> Start All
            </button>
          )}

          <button
            onClick={() => {
              setWallPage(0);
              setWallExpanded(true);
              wallRef.current?.requestFullscreen?.().catch(() => {});
            }}
            className="btn btn-secondary btn-sm"
            style={{
              display: "flex",
              alignItems: "center",
              gap: 5,
              fontSize: "11px",
              padding: "3px 8px",
              color: "var(--accent-cyan)",
              borderColor: "rgba(6, 182, 212, 0.4)",
            }}
            title="Expand whole monitoring wall to full screen"
          >
            <FullscreenIcon /> Fullscreen Wall
          </button>
        </div>
      </div>

      {/* Grid of Cameras */}
      <div ref={wallRef} className={wallExpanded ? "camera-wall-grid camera-wall-expanded" : "camera-wall-grid"} style={{
        display: "grid",
        gridTemplateColumns:
          layoutMode === "1x1" ? "1fr" :
          layoutMode === "2x2" ? "repeat(auto-fit, minmax(420px, 1fr))" :
          layoutMode === "3x3" ? "repeat(auto-fit, minmax(280px, 1fr))" :
          (cameras.length <= 2 ? "repeat(auto-fit, minmax(320px, 1fr))" : "repeat(auto-fit, minmax(280px, 1fr))"),
        gap: "10px",
      }}>
        {wallExpanded && <div className="camera-wall-controls">
          {wallPages > 1 && <>
            <button type="button" className="btn btn-secondary btn-sm" disabled={currentWallPage === 0}
              onClick={() => setWallPage(currentWallPage - 1)}>Previous</button>
            <span>{currentWallPage + 1} / {wallPages}</span>
            <button type="button" className="btn btn-secondary btn-sm" disabled={currentWallPage + 1 === wallPages}
              onClick={() => setWallPage(currentWallPage + 1)}>Next</button>
          </>}
          <button type="button" className="btn btn-secondary btn-sm" onClick={closeWall}>Exit fullscreen</button>
        </div>}
        {displayedCameras.map(cam => (
          <div key={cam.id} style={{ minWidth: 0 }}>
          <CameraCard
            cam={cam}
            isPlaying={!!playingMap[cam.id]}
            onTogglePlay={() => togglePlay(cam.id)}
            onOpenAIConfig={() => {
              setAiConfigModalCamId(cam.id);
            }}
          />
          <details className="card camera-wall-details" style={{ marginTop: 6 }}>
            <summary>Zones &amp; tripwires ({cam.zones?.length || 0} zones, {cam.tripwires?.length || 0} lines)</summary>
            {(cam.zones || []).map(zone => <div key={zone.id}>{zone.name} · {zone.type} · {zone.enabled === false ? "Disabled" : "Enabled"}</div>)}
            {(cam.tripwires || []).map(wire => <div key={wire.id}>{wire.name} · {(wire.direction || "both").replaceAll("_", " ")} · {wire.enabled === false ? "Disabled" : "Enabled"}</div>)}
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => setAiConfigModalCamId(cam.id)}>Edit camera rules</button>
          </details>
          <details className="card camera-wall-details" style={{ marginTop: 6 }}>
            <summary>Model diagnostics{diagnostics[cam.id]?.night ? " · Night mode" : ""}</summary>
            {frameStatus[cam.id] && <p>
              Capture FPS {frameStatus[cam.id].capture_fps_10s ?? "-"} / AI input FPS {frameStatus[cam.id].ai_submission_fps_10s ?? "-"} (10s) · Frame age {frameStatus[cam.id].frame_age_seconds ?? "—"}s · AI frames submitted {frameStatus[cam.id].ai_frames_submitted ?? "—"} ·
              Frames skipped {frameStatus[cam.id].ai_frames_skipped ?? "—"} · Reconnects {frameStatus[cam.id].reconnects ?? "—"}
            </p>}
            {(cam.selected_model_ids || []).map(id => {
              const model = diagnostics[cam.id]?.models?.[id];
              const state = id === "door_state" ? "Camera rule"
                : model?.filtered ? `${model.filtered} filtered`
                : model?.state === "ok" ? (model.accepted ? `${model.accepted} detected` : "No detection")
                : model?.state?.replaceAll("_", " ") || "Waiting";
              return <div key={id}>
                {id.replaceAll("_", " ")} · {model?.backend?.toUpperCase() || "—"} · {state}
                {model?.observed_result_fps_10s != null && ` · ${model.observed_result_fps_10s} result FPS`}
                {model?.failover_reason && " · Hailo fallback"}
                {model?.last_success && ` · Last success ${new Date(model.last_success * 1000).toLocaleTimeString()}`}
              </div>;
            })}
          </details>
          </div>
        ))}
        {wallExpanded && Array.from({ length: 4 - displayedCameras.length }, (_, index) =>
          <div className="camera-wall-empty" key={index} aria-hidden="true" />)}
      </div>

      {cameras.length === 0 && (
        <div className="glass-card" style={{
          padding: "var(--space-3xl)",
          textAlign: "center",
          color: "var(--text-muted)",
        }}>
          <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" style={{ opacity: 0.3, marginBottom: "var(--space-lg)" }}>
            <path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/>
          </svg>
          <div style={{ fontSize: "var(--font-md)", fontWeight: 600, color: "var(--text-primary)" }}>No cameras configured</div>
          <div style={{ fontSize: "var(--font-sm)", marginTop: "var(--space-sm)", marginBottom: "var(--space-lg)" }}>
            Go to Settings → Cameras to configure your RTSP camera streams
          </div>
          <Link to="/settings" className="btn btn-primary btn-sm" style={{ textDecoration: "none", display: "inline-block" }}>
            Configure Cameras in Settings
          </Link>
        </div>
      )}

      {/* Per-Camera AI Models, Visual ROI & Monitoring Schedule Modal */}
      {aiConfigModalCamId !== null && (
        <CameraAIConfigModal
          initialCameraId={aiConfigModalCamId}
          initialView="camera_rules"
          onClose={() => setAiConfigModalCamId(null)}
          onSaved={() => {
            fetchCameras();
          }}
        />
      )}
    </div>
  );
}
