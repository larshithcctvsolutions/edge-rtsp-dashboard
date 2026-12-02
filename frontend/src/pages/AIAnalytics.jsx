import { Link } from "react-router-dom";
import CameraAIConfigModal from "../components/CameraAIConfigModal";

export default function AIAnalytics() {
  return (
    <div style={{ animation: "fade-in 0.3s ease both" }}>
      <div className="workspace-analytics-links overview-light">
        <Link className="btn btn-secondary btn-sm" to="/settings?tab=cameras">Camera management</Link>
        <Link className="btn btn-secondary btn-sm" to="/settings?tab=models">AI Models catalog</Link>
      </div>
      <CameraAIConfigModal embedded={true} initialView="overview" />
    </div>
  );
}

