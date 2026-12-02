import React, { useState } from "react";
import { usePiP } from "../context/pip";

export default function FloatingPiP() {
  const { pipCamera, closePip } = usePiP();
  const [streamMode, setStreamMode] = useState("direct");
  const [useHls, setUseHls] = useState(false);
  const [isMinimized, setIsMinimized] = useState(false);
  const [isLarge, setIsLarge] = useState(false);

  if (!pipCamera) return null;

  const effectiveMode = streamMode;
  const streamUrl = effectiveMode === "direct"
    ? `/api/v1/cameras/${encodeURIComponent(pipCamera.id)}/stream`
    : `/api/v1/media/${useHls ? "hls" : "webrtc"}/${encodeURIComponent(pipCamera.id)}/`;

  const width = isMinimized ? 260 : isLarge ? 480 : 340;
  const height = isMinimized ? 44 : isLarge ? 270 : 192;

  return (
    <div
      style={{
        position: "fixed",
        bottom: 24,
        right: 24,
        width: width,
        height: isMinimized ? 44 : height + 44,
        background: "rgba(15, 17, 26, 0.95)",
        backdropFilter: "blur(16px)",
        borderRadius: "var(--radius-lg)",
        border: "1px solid rgba(96, 165, 250, 0.4)",
        boxShadow: "0 16px 36px rgba(0, 0, 0, 0.6), 0 0 20px rgba(59, 130, 246, 0.2)",
        zIndex: 9999,
        overflow: "hidden",
        display: "flex",
        flexDirection: "column",
        transition: "width 0.25s ease, height 0.25s ease, transform 0.2s ease",
        animation: "slide-in 0.3s cubic-bezier(0.16, 1, 0.3, 1) both",
      }}
    >
      {/* Header / Title Bar */}
      <div
        style={{
          height: 44,
          minHeight: 44,
          padding: "0 12px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          background: "linear-gradient(90deg, rgba(30, 41, 59, 0.8), rgba(15, 23, 42, 0.9))",
          borderBottom: isMinimized ? "none" : "1px solid var(--border-subtle)",
          userSelect: "none",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className="live-dot" style={{ width: 8, height: 8 }} />
          <span
            style={{
              fontSize: "13px",
              fontWeight: 600,
              color: "#fff",
              whiteSpace: "nowrap",
              overflow: "hidden",
              textOverflow: "ellipsis",
              maxWidth: isMinimized ? 100 : 140,
            }}
            title={pipCamera.name}
          >
            {pipCamera.name}
          </span>
          <span
            className="chip chip--purple"
            style={{ fontSize: "9px", padding: "1px 5px", textTransform: "uppercase" }}
          >
            PiP
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {!isMinimized && (
            <>
              <button
                onClick={() => setStreamMode(streamMode === "direct" ? "webrtc" : "direct")}
                className="btn btn-ghost btn-sm"
                style={{ padding: "2px 6px", fontSize: "10px", height: 24, minWidth: "unset" }}
                title="Toggle Direct Live (H.265/Universal) / WebRTC"
              >
                {streamMode === "direct" ? "⚡ Live" : "🌐 WebRTC"}
              </button>

              {effectiveMode === "webrtc" && (
                <button
                  onClick={() => setUseHls(!useHls)}
                  className="btn btn-ghost btn-sm"
                  style={{ padding: "2px 6px", fontSize: "10px", height: 24, minWidth: "unset" }}
                  title="Toggle WebRTC / HLS protocol"
                >
                  {useHls ? "HLS" : "WebRTC"}
                </button>
              )}

              <button
                onClick={() => setIsLarge(!isLarge)}
                className="btn btn-ghost btn-sm"
                style={{ padding: "2px 6px", fontSize: "11px", height: 24, minWidth: "unset" }}
                title={isLarge ? "Normal size" : "Expand window"}
              >
                {isLarge ? "🗗" : "🗖"}
              </button>
            </>
          )}

          <button
            onClick={() => setIsMinimized(!isMinimized)}
            className="btn btn-ghost btn-sm"
            style={{ padding: "2px 6px", fontSize: "12px", height: 24, minWidth: "unset" }}
            title={isMinimized ? "Restore player" : "Minimize"}
          >
            {isMinimized ? "▲" : "▼"}
          </button>

          <button
            onClick={closePip}
            className="btn btn-ghost btn-sm"
            style={{
              padding: "2px 6px",
              fontSize: "13px",
              height: 24,
              minWidth: "unset",
              color: "var(--accent-red)",
            }}
            title="Close Picture in Picture"
          >
            ✕
          </button>
        </div>
      </div>

      {/* Video Content */}
      {!isMinimized && (
        <div style={{ position: "relative", flex: 1, background: "#000", overflow: "hidden" }}>
          {streamMode === "direct" ? (
            <img
              src={streamUrl}
              alt={pipCamera.name}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "contain",
                display: "block",
                background: "#000",
              }}
            />
          ) : (
            <iframe
              src={streamUrl}
              title={`PiP-${pipCamera.name}`}
              style={{
                width: "100%",
                height: "100%",
                border: "none",
                display: "block",
              }}
              allowFullScreen
            />
          )}
        </div>
      )}
    </div>
  );
}
