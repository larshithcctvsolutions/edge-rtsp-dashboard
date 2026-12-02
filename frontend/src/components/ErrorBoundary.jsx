import React from "react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, errorInfo) {
    console.error("[ErrorBoundary] Caught error:", error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{
          padding: "var(--space-2xl)",
          margin: "var(--space-xl) auto",
          maxWidth: 600,
          background: "var(--bg-surface-raised)",
          borderRadius: "var(--radius-lg)",
          border: "1px solid var(--border-subtle)",
          textAlign: "center",
          boxShadow: "0 8px 32px rgba(0,0,0,0.4)",
        }}>
          <div style={{ fontSize: 44, marginBottom: "var(--space-md)" }}>⚠️</div>
          <h2 style={{ fontSize: "var(--font-xl)", fontWeight: 700, color: "var(--text-primary)", marginBottom: "var(--space-sm)" }}>
            Something went wrong in this view
          </h2>
          <p style={{ fontSize: "var(--font-sm)", color: "var(--text-muted)", marginBottom: "var(--space-xl)", lineHeight: 1.5 }}>
            {this.state.error?.message || "An unexpected error occurred while rendering this tab."}
          </p>
          <div style={{ display: "flex", gap: "var(--space-md)", justifyContent: "center" }}>
            <button
              className="btn btn-primary"
              onClick={() => {
                this.setState({ hasError: false, error: null });
                window.location.reload();
              }}
            >
              ↻ Reload Page
            </button>
            <button
              className="btn btn-ghost"
              onClick={() => {
                this.setState({ hasError: false, error: null });
                window.location.href = "/";
              }}
            >
              Go to Overview
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
