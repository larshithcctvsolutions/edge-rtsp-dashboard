import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import { createPortal } from 'react-dom';
import { getMediaUrl } from '../config';
import DoorCameraSettings from './DoorCameraSettings';

const TRIPWIRE_DIRECTIONS = [
  ['both', 'Both directions'],
  ['left_to_right', 'Left to right'],
  ['right_to_left', 'Right to left'],
];

function TripwireArrows({ start, end, direction, color }) {
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  if (dx === 0 && dy === 0) return null;

  const x = (start[0] + end[0]) * 500;
  const y = (start[1] + end[1]) * 500;
  // The tracker labels a negative crossing cross product left_to_right.
  const angle = Math.atan2(-dx, dy) * 180 / Math.PI;
  return (
    <g transform={`translate(${x} ${y}) rotate(${angle})`} fill="none"
      stroke={color} strokeWidth="5" strokeLinecap="round" strokeLinejoin="round">
      {direction !== 'right_to_left' && <path d="M 0 0 H 48 M 32 -13 L 48 0 L 32 13" />}
      {direction !== 'left_to_right' && <path d="M 0 0 H -48 M -32 -13 L -48 0 L -32 13" />}
    </g>
  );
}

// ── Model & Rule Definitions ──────────────────────────────────────────────
const AI_RULE_CATALOG = [
  { id: 'helmet', name: 'Helmet Detection', version: '1.0', icon: '⛑️', type: 'OpenVINO CPU',
    description: 'Detects helmets on people.', defaultClasses: ['helmet'], defaultThreshold: 0.65 },
  { id: 'mask', name: 'Face Mask Detection', version: '1.0', icon: '😷', type: 'OpenVINO CPU',
    description: 'Detects whether a visible face is wearing a mask.', defaultClasses: ['mask', 'no mask'],
    defaultThreshold: 0.65 },
  {
    id: 'door_state',
    name: 'Door & shutter open / close',
    version: '1.0',
    icon: '🚪',
    type: 'Calibrated camera region',
    description: 'Records confirmed transitions between open and closed.',
    cameraCalibration: true,
  },
  {
    id: 'person_vehicle',
    name: 'Person & Vehicle Intrusion',
    version: '1.2',
    icon: '👤🚗',
    type: 'Hailo8_Neural_Detector',
    defaultClasses: ['person', 'car', 'motorcycle', 'truck', 'bus', 'bicycle', 'backpack', 'handbag', 'suitcase'],
    description: 'Real-time human, vehicle, and carrying luggage detection accelerated on Hailo-8 NPU.',
    defaultThreshold: 0.35,
  },
  {
    id: 'face_detection',
    name: 'Face Recognition & Access',
    version: '2.1',
    icon: '🔍',
    type: 'Deep_Embedding_Vector',
    defaultClasses: ['face', 'person'],
    description: 'Biometric face recognition with 512-D embeddings, cosine similarity, and watchlist match.',
    defaultThreshold: 0.45,
  },
  {
    id: 'fall_detection',
    name: 'Human Pose & Fall Detection',
    version: '1.1',
    icon: '🧍',
    type: 'OpenVINO_Pose_Detector',
    defaultClasses: ['FallDown', 'Sitting', 'Bending', 'CameraTemper'],
    description: 'Detects sudden slips, falls, abnormal bending, and camera angle tamper events.',
    defaultThreshold: 0.70,
  },
  {
    id: 'weapon',
    name: 'Weapon & Armed Threat Alert',
    version: '1.0',
    icon: '🔫',
    type: 'Security_Threat_Net',
    defaultClasses: ['Gun', 'Stick'],
    description: 'Rapid threat classification for visible firearms, guns, and blunt weapons.',
    defaultThreshold: 0.70,
  },
  {
    id: 'fire_smoke',
    name: 'Fire & Smoke Hazard Alert',
    version: '1.1',
    icon: '🔥',
    type: 'Thermal_Visual_Detector',
    defaultClasses: ['Fire', 'Smoke'],
    description: 'Early optical warning for flame ignition, combustion, and smoke hazards.',
    defaultThreshold: 0.50,
  },
  {
    id: 'animal',
    name: 'Animal Perimeter Intrusion',
    version: '1.0',
    icon: '🐾',
    type: 'Perimeter_Fauna_Net',
    defaultClasses: ['cat', 'dog', 'cow', 'horse', 'sheep', 'bird', 'bear'],
    description: 'Detects stray livestock, cattle, dogs, and pets crossing perimeter boundaries.',
    defaultThreshold: 0.40,
  },
  {
    id: 'gender',
    name: 'Gender & Demographic Analysis',
    version: '1.0',
    icon: '⚧',
    type: 'Demographic_Classifier',
    defaultClasses: ['Male', 'Female', 'M_face', 'F_face'],
    description: 'Classifies male and female individuals, demographic presence, and face orientations.',
    defaultThreshold: 0.45,
  },
];

const MONITORING_PRESETS = [
  {
    key: '24x7',
    label: '🟢 24x7 Continuous',
    desc: 'Always armed and monitoring 24 hours every day',
    windows: [{ days: [0, 1, 2, 3, 4, 5, 6], start: '00:00', end: '00:00' }],
  },
  {
    key: 'night_guard',
    label: '🌙 Night Guard (20:00 - 08:00)',
    desc: 'Monitors overnight from 8:00 PM to 8:00 AM every night',
    windows: [{ days: [0, 1, 2, 3, 4, 5, 6], start: '20:00', end: '08:00' }],
  },
  {
    key: 'business_hours',
    label: '🏢 Business Hours (09:00 - 18:00)',
    desc: 'Monitors weekdays Monday through Friday during work hours',
    windows: [{ days: [0, 1, 2, 3, 4], start: '09:00', end: '18:00' }],
  },
  {
    key: 'after_hours',
    label: '🔒 After-Hours & Weekends',
    desc: 'Monitors outside business hours and full 24h on weekends',
    windows: [
      { days: [0, 1, 2, 3, 4], start: '18:00', end: '09:00' },
      { days: [5, 6], start: '00:00', end: '00:00' },
    ],
  },
  {
    key: 'custom',
    label: '⚙️ Custom Schedule',
    desc: 'Specify custom days and hours',
    windows: [],
  },
];

const WEEKDAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];

export default function CameraAIConfigModal({
  initialCameraId = null,
  initialView = null, // 'overview' | 'camera_rules' | 'rule_editor'
  onClose,
  onSaved,
  embedded = false,
}) {
  const [cameras, setCameras] = useState([]);
  const [_loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState(null);
  const [siteName, setSiteName] = useState('');
  const [unitId, setUnitId] = useState('');

  // View state: 'overview' (Screenshot 1), 'camera_rules' (Screenshot 2), 'rule_editor' (Screenshot 3)
  const [view, setView] = useState(() => initialView || (initialCameraId ? 'camera_rules' : 'overview'));
  const [selectedCamId, setSelectedCamId] = useState(initialCameraId);
  const [selectedRuleId, setSelectedRuleId] = useState(null);

  // Search / filter for Master Table (Screenshot 1)
  const [searchSite, setSearchSite] = useState('');
  const [searchUnit, setSearchUnit] = useState('');
  const [searchName, setSearchName] = useState('');
  const [searchCamId, setSearchCamId] = useState('');
  const [searchRule, setSearchRule] = useState('');
  const [selectedRowIds, setSelectedRowIds] = useState(new Set());

  // Editing state for the active camera
  const [activeCameraData, setActiveCameraData] = useState(null);

  // Editor Sub-tab in Rule Editor (Screenshot 3): 'model' | 'roi' | 'monitoring' | 'json'
  const [editorTab, setEditorTab] = useState('model');

  // ROI canvas drawing state
  const [drawingMode, setDrawingMode] = useState('polygon'); // 'polygon' | 'tripwire' | 'exclusion'
  const [drawingPoints, setDrawingPoints] = useState([]);
  const [wirePoints, setWirePoints] = useState([]);
  const [zoneName, setZoneName] = useState('Zone 1');
  const [wireName, setWireName] = useState('Tripwire 1');
  const [wireDirection, setWireDirection] = useState('both');
  const [wireInDirection, _setWireInDirection] = useState('left_to_right');
  const [loiteringSec, setLoiteringSec] = useState(0);
  const [jsonPasteValue, setJsonPasteValue] = useState('');
  const [jsonPasteError, setJsonPasteError] = useState('');
  const [frameTimestamp, setFrameTimestamp] = useState(() => Date.now());
  const [frameError, setFrameError] = useState(false);
  const [doorStates, setDoorStates] = useState({});
  const [showDoorSetup, setShowDoorSetup] = useState(false);

  const containerRef = useRef(null);
  const svgRef = useRef(null);
  const imgRef = useRef(null);

  const showToast = (message, type = 'success') => {
    setToast({ message, type });
    setTimeout(() => setToast(null), 3500);
  };

  const getAuthHeaders = useCallback(() => {
    const headers = { 'Content-Type': 'application/json' };
    const token = localStorage.getItem('token');
    if (token) headers['Authorization'] = `Bearer ${token}`;
    return headers;
  }, []);

  // Load cameras list from backend
  const loadCameras = useCallback(async () => {
    try {
      setLoading(true);
      const res = await fetch('/api/v1/cameras', { credentials: 'include', headers: getAuthHeaders() });
      if (res.ok) {
        const data = await res.json();
        const list = Array.isArray(data) ? data : [];
        setCameras(list);
        if (list.some(camera => camera.id === initialCameraId)) {
          setSelectedCamId(current => current || initialCameraId);
        }
      }
    } catch (e) {
      console.error('Failed to load cameras:', e);
    } finally {
      setLoading(false);
    }
  }, [getAuthHeaders, initialCameraId]);

  const [modelRuntime, setModelRuntime] = useState({});
  useEffect(() => {
    const controller = new AbortController();
    const load = () => fetch('/api/v1/models', { signal: controller.signal, credentials: 'include', headers: getAuthHeaders() })
      .then(response => response.ok ? response.json() : [])
      .then(models => {
        if (Array.isArray(models) && !controller.signal.aborted) {
          setModelRuntime(Object.fromEntries(models.map(model => [model.id, model])));
        }
      }).catch(() => {});
    load();
    const timer = setInterval(load, 10000);
    return () => { clearInterval(timer); controller.abort(); };
  }, [getAuthHeaders]);

  function engineLabel(id) {
    const model = modelRuntime[id];
    if (model?.camera_calibration) return 'CPU · calibrated region';
    if (model?.runtime?.error) return 'Unavailable';
    if (model?.validation_backend === 'hailo') return 'CPU · Hailo pose validation';
    if (model?.runtime?.backend === 'hailo') return 'Hailo NPU';
    return model?.runtime?.backend === 'cpu' ? 'CPU' : 'Not loaded';
  }

  // Load site and device identity from backend config or health
  const loadSiteIdentity = useCallback(async () => {
    try {
      const res = await fetch('/api/v1/config', { credentials: 'include', headers: getAuthHeaders() });
      if (res.ok) {
        const cfg = await res.json();
        if (cfg?.site?.name) setSiteName(cfg.site.name);
        if (cfg?.device?.id) setUnitId(cfg.device.id);
        else if (cfg?.site?.id) setUnitId(cfg.site.id);
      } else {
        const hRes = await fetch('/api/v1/system/health', { credentials: 'include', headers: getAuthHeaders() });
        if (hRes.ok) {
          const h = await hRes.json();
          if (h?.site_name) setSiteName(h.site_name);
          if (h?.device_id) setUnitId(h.device_id);
        }
      }
    } catch (e) {
      console.warn('Failed to load site identity:', e);
    }
  }, [getAuthHeaders]);

  useEffect(() => {
    loadCameras();
    loadSiteIdentity();
    const onCfgUpdated = () => loadSiteIdentity();
    window.addEventListener('config_updated', onCfgUpdated);
    return () => window.removeEventListener('config_updated', onCfgUpdated);
  }, [loadCameras, loadSiteIdentity]);

  useEffect(() => {
    const controller = new AbortController();
    const load = () => fetch('/api/v1/cameras/door-states', {
      credentials: 'include', headers: getAuthHeaders(), signal: controller.signal,
    }).then(response => response.ok ? response.json() : null)
      .then(data => { if (data && !controller.signal.aborted) setDoorStates(data); })
      .catch(() => {});
    load();
    const timer = setInterval(load, 5000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [getAuthHeaders]);

  const doorLabel = (camera) => {
    const status = doorStates[camera.id] || camera.door_state;
    const label = (state) => ({ open: 'Open', closed: 'Closed', uncertain: 'Uncertain', uncalibrated: 'Calibrate',
      off: 'Off', not_configured: 'Not configured' })[state] || 'Waiting';
    if (!camera.door_state_roi && !camera.door2_state_roi && !camera.shutter_state_roi && !camera.shutter2_state_roi) {
      return 'Not configured';
    }
    return [
      camera.door_state_roi && `Door: ${label(status?.state)}`,
      camera.door2_state_roi && `Door 2: ${label(status?.door2?.state)}`,
      camera.shutter_state_roi && `Shutter: ${label(status?.shutter?.state)}`,
      camera.shutter2_state_roi && `Shutter 2: ${label(status?.shutter2?.state)}`,
    ].filter(Boolean).join(' · ');
  };

  useEffect(() => {
    if (!onClose) return;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        if (view === 'rule_editor') {
          setView('camera_rules');
        } else if (view === 'camera_rules') {
          setView('overview');
        } else {
          onClose();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose, view]);

  // When selectedCamId changes, initialize activeCameraData
  useEffect(() => {
    if (selectedCamId && cameras.length > 0) {
      const match = cameras.find(c => c.id === selectedCamId);
      if (match) {
        setActiveCameraData(prev => prev?.id === match.id ? prev : JSON.parse(JSON.stringify(match)));
      }
    }
  }, [selectedCamId, cameras]);

  // Refresh ROI snapshot frame automatically when switching cameras or opening ROI tab
  useEffect(() => {
    if (selectedCamId && editorTab === 'roi') {
      setFrameTimestamp(Date.now());
      setFrameError(false);
    }
  }, [selectedCamId, editorTab]);

  // Current camera object
  const currentCam = useMemo(() => {
    if (activeCameraData && activeCameraData.id === selectedCamId) return activeCameraData;
    return cameras.find(c => c.id === selectedCamId) || null;
  }, [activeCameraData, cameras, selectedCamId]);

  const displaySiteName = siteName || 'SAI AI PROJECT';
  const displayUnitId = unitId || 'DEV1001';

  // Filtered cameras for Master Table (Screenshot 1)
  const filteredCameras = useMemo(() => {
    return cameras.filter(cam => {
      const cSite = cam.site_name || displaySiteName;
      const cUnit = cam.unit_id || displayUnitId;
      const siteMatches = cSite.toLowerCase().includes(searchSite.toLowerCase());
      const unitMatches = cUnit.toLowerCase().includes(searchUnit.toLowerCase());
      const nameMatches = (cam.name || '').toLowerCase().includes(searchName.toLowerCase());
      const idMatches = (cam.id || '').toLowerCase().includes(searchCamId.toLowerCase());
      
      const activeRules = (cam.model_ids && cam.model_ids.length > 0)
        ? cam.model_ids.map(mid => AI_RULE_CATALOG.find(r => r.id === mid)?.name || mid).join(' ')
        : 'Person & Vehicle Intrusion';
      const ruleMatches = `${activeRules} Door & shutter open / close`.toLowerCase().includes(searchRule.toLowerCase());

      return siteMatches && unitMatches && nameMatches && idMatches && ruleMatches;
    });
  }, [cameras, searchSite, searchUnit, searchName, searchCamId, searchRule, displaySiteName, displayUnitId]);

  // Save current camera AI configuration
  const handleSaveCameraConfig = async (camToSave = null, changes = null) => {
    const target = camToSave || activeCameraData;
    if (!target || !target.id || saving) return false;
    setSaving(true);
    try {
      const res = await fetch(`/api/v1/cameras/${target.id}/ai-config`, {
        method: 'POST',
        headers: getAuthHeaders(),
        credentials: 'include',
        body: JSON.stringify(changes || target),
      });

      if (res.ok) {
        const result = await res.json();
        showToast(changes ? 'Tripwires saved.' : `AI rules and ROI saved successfully for ${target.name || target.id}!`, 'success');
        if (changes) {
          setCameras(prev => prev.map(cam => cam.id === target.id ? { ...cam, ...changes } : cam));
          setActiveCameraData(prev => prev?.id === target.id ? { ...prev, ...changes } : prev);
        } else {
          await loadCameras();
        }
        if (onSaved) onSaved(result);
        if (view === 'rule_editor') {
          setView('camera_rules');
        }
        return true;
      } else {
        const err = await res.json().catch(() => ({}));
        showToast(err.detail || 'Failed to save configuration', 'error');
      }
    } catch (e) {
      showToast(`Network error: ${e.message}`, 'error');
    } finally {
      setSaving(false);
    }
    return false;
  };

  const frameUrl = useMemo(() => {
    if (!currentCam?.id) return '';
    return getMediaUrl(`/api/v1/cameras/${currentCam.id}/frame?t=${frameTimestamp}`);
  }, [currentCam?.id, frameTimestamp]);

  // Helper to get normalized click point on camera image
  const getNormalizedPoint = (e) => {
    const el = imgRef.current || svgRef.current || containerRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    return [Math.round(x * 1000) / 1000, Math.round(y * 1000) / 1000];
  };

  // Canvas click handler for drawing points
  const handleCanvasClick = (e) => {
    if (saving) return;
    const pt = getNormalizedPoint(e);
    if (!pt) return;

    if (drawingMode === 'polygon' || drawingMode === 'exclusion') {
      setDrawingPoints(prev => [...prev, pt]);
    } else if (drawingMode === 'tripwire') {
      if (wirePoints.length >= 2) {
        setWirePoints([pt]);
      } else {
        setWirePoints(prev => [...prev, pt]);
      }
    }
  };

  // Add drawn polygon zone to camera state
  const handleSaveZone = () => {
    if (drawingPoints.length < 3) {
      alert('A polygon ROI requires at least 3 points.');
      return;
    }
    const newZone = {
      id: `zone_${Date.now()}`,
      name: zoneName || `Zone ${(activeCameraData?.zones?.length || 0) + 1}`,
      points: drawingPoints,
      type: drawingMode === 'exclusion' ? 'exclusion' : 'inclusion',
      loitering_seconds: Number(loiteringSec) || 0,
      enabled: true,
    };
    setActiveCameraData(prev => ({
      ...prev,
      zones: [...(prev?.zones || []), newZone],
    }));
    setDrawingPoints([]);
    setZoneName(`Zone ${(activeCameraData?.zones?.length || 0) + 2}`);
    setLoiteringSec(0);
    showToast(`Added ${newZone.name} (${newZone.type})`);
  };

  // Persist the line before clearing the drawing.
  const handleSaveTripwire = async () => {
    if (wirePoints.length !== 2) {
      alert('A tripwire line requires exactly 2 endpoints (start and end).');
      return;
    }
    const newWire = {
      id: `tw_${Date.now()}`,
      name: wireName || `Tripwire ${(activeCameraData?.tripwires?.length || 0) + 1}`,
      line: wirePoints,
      direction: wireDirection,
      in_direction: wireInDirection,
      alert_classes: activeCameraData?.allowed_classes || ['person', 'car'],
      enabled: true,
    };
    const tripwires = [...(currentCam?.tripwires || []), newWire];
    if (await handleSaveCameraConfig(currentCam, { tripwires })) {
      setWirePoints([]);
      setWireName(`Tripwire ${tripwires.length + 1}`);
    }
  };

  // Delete zone
  const handleDeleteZone = (id) => {
    setActiveCameraData(prev => ({
      ...prev,
      zones: (prev?.zones || []).filter(z => z.id !== id),
    }));
  };

  // Delete tripwire
  const handleDeleteTripwire = (id) => {
    const tripwires = (currentCam?.tripwires || []).filter(tw => tw.id !== id);
    handleSaveCameraConfig(currentCam, { tripwires });
  };

  // Parse and apply pasted JSON coordinates
  const handleApplyJsonCoordinates = () => {
    setJsonPasteError('');
    try {
      const parsed = JSON.parse(jsonPasteValue.trim());
      if (Array.isArray(parsed) && parsed.length >= 3 && Array.isArray(parsed[0])) {
        // Direct coordinates array: [[x, y], ...]
        const valid = parsed.every(p => Array.isArray(p) && p.length === 2 && !isNaN(p[0]) && !isNaN(p[1]));
        if (!valid) throw new Error('Points must be [[x, y], [x, y], ...]');
        setDrawingPoints(parsed);
        showToast(`Loaded ${parsed.length} polygon points from JSON`);
      } else if (parsed && typeof parsed === 'object') {
        // Full zone or config object
        if (Array.isArray(parsed.points)) {
          setDrawingPoints(parsed.points);
          if (parsed.name) setZoneName(parsed.name);
          showToast(`Loaded zone '${parsed.name || 'custom'}' from JSON`);
        } else if (Array.isArray(parsed.zones)) {
          setActiveCameraData(prev => ({ ...prev, zones: parsed.zones }));
          showToast(`Imported ${parsed.zones.length} zones from JSON`);
        } else {
          throw new Error("JSON must contain an array of points '[[x, y], ...]' or a 'points' property");
        }
      } else {
        throw new Error('Unrecognized JSON format. Expected array of coordinate pairs.');
      }
    } catch (e) {
      setJsonPasteError(e.message);
    }
  };

  // Quick preset monitoring hours selector
  const handleSelectPresetSchedule = (preset) => {
    setActiveCameraData(prev => ({
      ...prev,
      monitoring: {
        enabled: true,
        timezone: prev?.monitoring?.timezone || 'Asia/Kolkata',
        windows: JSON.parse(JSON.stringify(preset.windows)),
      },
    }));
    showToast(`Applied ${preset.label}`);
  };

  // Toggle rule on camera and persist immediately
  const handleToggleRule = (ruleId) => {
    if (!activeCameraData) return;
    const currentModels = activeCameraData.model_ids != null
      ? [...activeCameraData.model_ids]
      : ['person_vehicle', 'face_detection'];

    const exists = currentModels.includes(ruleId);
    let next;
    if (exists) {
      next = currentModels.filter(id => id !== ruleId);
    } else {
      next = [...currentModels, ruleId];
    }
    const updated = {
      ...activeCameraData,
      model_ids: next,
    };
    setActiveCameraData(updated);
    handleSaveCameraConfig(updated);
  };

  // Export cameras configuration to JSON file
  const handleExportConfig = () => {
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(cameras, null, 2));
    const a = document.createElement('a');
    a.setAttribute('href', dataStr);
    a.setAttribute('download', `scanalitix_ai_config_${new Date().toISOString().slice(0, 10)}.json`);
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const modalInner = (
    <div
      className="glass-card overview-light management-workspace ai-rules-workspace"
      style={{
        width: '100%',
        maxWidth: embedded ? '100%' : (view === 'overview' ? 1280 : 1180),
        maxHeight: embedded ? 'none' : '94vh',
        display: 'flex',
        flexDirection: 'column',
        background: 'var(--bg-surface)',
        border: '1px solid var(--border-primary)',
        borderRadius: 'var(--radius-lg)',
        boxShadow: embedded ? 'none' : '0 20px 60px rgba(0, 0, 0, 0.75)',
        overflow: 'hidden',
        position: 'relative',
        animation: 'fade-in 0.3s ease both',
      }}
      onClick={e => e.stopPropagation()}
    >
        {/* Toast notification */}
        {toast && (
          <div
            style={{
              position: 'absolute',
              top: 16,
              right: 20,
              zIndex: 100,
              padding: '10px 18px',
              borderRadius: 'var(--radius-md)',
              background: toast.type === 'error' ? 'var(--accent-red)' : 'var(--accent-green)',
              color: '#fff',
              fontSize: 'var(--font-sm)',
              fontWeight: 600,
              boxShadow: '0 8px 24px rgba(0,0,0,0.5)',
            }}
          >
            {toast.type === 'error' ? '✕' : '✓'} {toast.message}
          </div>
        )}

        {/* Modal Top Header with Enterprise Navigation Tabs (Screenshot 1 & 2) */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '8px 16px',
            borderBottom: '1px solid var(--border-subtle)',
            background: 'var(--bg-surface)',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
            <div style={{ width: 6, height: 26, background: 'var(--accent-blue)', borderRadius: 3 }} />
            <div>
              <div style={{ fontSize: '17px', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '0.02em' }}>
                {displaySiteName.toUpperCase()} • AI ANALYTIC INFORMATION
              </div>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                Unit ID: {displayUnitId} • Neural Analytics Allocation, Visual ROI Boundary Polygons & Monitoring Hours
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {view !== 'overview' && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setView('overview')}
                style={{ fontSize: '12px', padding: '4px 10px' }}
              >
                ◀ All Cameras
              </button>
            )}
            {view === 'rule_editor' && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setView('camera_rules')}
                style={{ fontSize: '12px', padding: '4px 10px' }}
              >
                Rules List ({currentCam?.id})
              </button>
            )}
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              onClick={handleExportConfig}
              title="Export configuration JSON"
              style={{ fontSize: '12px', padding: '4px 10px' }}
            >
              📥 Export
            </button>
            {onClose && (
              <button
                type="button"
                onClick={onClose}
                className="btn btn-ghost btn-sm"
                style={{ fontSize: '16px', padding: '4px 10px', color: 'var(--text-muted)' }}
                title="Close modal (Esc)"
              >
                ✕
              </button>
            )}
          </div>
        </div>

        {/* Navigation Breadcrumb Tabs matching Screenshot 1 */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            borderBottom: '1px solid var(--border-subtle)',
            padding: '0 16px',
            background: 'var(--bg-surface-raised)',
            gap: 16,
            overflowX: 'auto',
          }}
        >
          <button
            type="button"
            onClick={() => setView('overview')}
            style={{
              padding: '8px 4px',
              border: 'none',
              background: 'transparent',
              fontSize: '12px',
              fontWeight: 700,
              textTransform: 'uppercase',
              letterSpacing: '0.05em',
              color: view === 'overview' ? 'var(--accent-blue)' : 'var(--text-muted)',
              borderBottom: view === 'overview' ? '2px solid var(--accent-blue)' : '2px solid transparent',
              cursor: 'pointer',
            }}
          >
            AI Analytic Information
          </button>
          {selectedCamId && (
            <button
              type="button"
              onClick={() => setView('camera_rules')}
              style={{
                padding: '8px 4px',
                border: 'none',
                background: 'transparent',
                fontSize: '12px',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                color: view === 'camera_rules' ? 'var(--accent-blue)' : 'var(--text-muted)',
                borderBottom: view === 'camera_rules' ? '2px solid var(--accent-blue)' : '2px solid transparent',
                cursor: 'pointer',
              }}
            >
              Camera Rules ({currentCam?.name || selectedCamId})
            </button>
          )}
          {view === 'rule_editor' && (
            <button
              type="button"
              style={{
                padding: '8px 4px',
                border: 'none',
                background: 'transparent',
                fontSize: '12px',
                fontWeight: 700,
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                color: 'var(--accent-cyan)',
                borderBottom: '2px solid var(--accent-cyan)',
                cursor: 'pointer',
              }}
            >
              Rule & ROI & Hours Editor
            </button>
          )}
        </div>

        {/* Modal Body: Switch between 3 views */}
        <div style={{ flex: 1, overflowY: 'auto', padding: '10px 14px' }}>
          {/* ==================================================================== */}
          {/* VIEW 1: MASTER AI ANALYTIC INFORMATION TABLE (SCREENSHOT 1)           */}
          {/* ==================================================================== */}
          {view === 'overview' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              {/* Header row with table filters and actions */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
                <div style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>
                  Total Cameras: <strong style={{ color: 'var(--text-primary)' }}>{cameras.length}</strong> • Showing configured neural analytics, perimeter zones, and monitoring schedules.
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      if (cameras.length > 0) {
                        setSelectedCamId(cameras[0].id);
                        setActiveCameraData(JSON.parse(JSON.stringify(cameras[0])));
                        setView('camera_rules');
                      }
                    }}
                    style={{ fontSize: '12px', padding: '6px 14px' }}
                  >
                    + Add AI Configuration
                  </button>
                </div>
              </div>

              {/* Master Enterprise Table matching Screenshot 1 */}
              <div style={{ overflowX: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)' }}>
                <table className="lcs-table" style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
                  <thead>
                    <tr style={{ background: 'var(--bg-table)', color: 'var(--text-primary)', textAlign: 'left', fontWeight: 600 }}>
                      <th style={{ width: 36, padding: '5px 8px' }}>
                        <input
                          type="checkbox"
                          checked={selectedRowIds.size === filteredCameras.length && filteredCameras.length > 0}
                          onChange={(e) => {
                            if (e.target.checked) setSelectedRowIds(new Set(filteredCameras.map(c => c.id)));
                            else setSelectedRowIds(new Set());
                          }}
                        />
                      </th>
                      <th style={{ padding: '5px 8px' }}>Site Name ↑</th>
                      <th style={{ padding: '5px 8px' }}>Unit ID ↑</th>
                      <th style={{ padding: '5px 8px' }}>Camera Name ↑</th>
                      <th style={{ padding: '5px 8px' }}>Camera ID ↑</th>
                      <th style={{ padding: '5px 8px' }}>Analytic Rules ↑</th>
                      <th style={{ padding: '5px 8px' }}>ROI / Lines</th>
                      <th style={{ padding: '5px 8px' }}>Monitoring Hours</th>
                      <th style={{ padding: '5px 8px', textAlign: 'right' }}>Actions</th>
                    </tr>
                    {/* Search / Filter Sub-header matching Screenshot 1 */}
                    <tr style={{ background: 'var(--bg-surface-raised)', borderBottom: '1px solid var(--border-subtle)' }}>
                      <th style={{ padding: '3px 6px' }}></th>
                      <th style={{ padding: '3px 6px' }}>
                        <input
                          className="form-input"
                          placeholder="Contains"
                          value={searchSite}
                          onChange={e => setSearchSite(e.target.value)}
                          style={{ fontSize: '11px', padding: '2px 6px', height: 22 }}
                        />
                      </th>
                      <th style={{ padding: '3px 6px' }}>
                        <input
                          className="form-input"
                          placeholder="Contains"
                          value={searchUnit}
                          onChange={e => setSearchUnit(e.target.value)}
                          style={{ fontSize: '11px', padding: '2px 6px', height: 22 }}
                        />
                      </th>
                      <th style={{ padding: '3px 6px' }}>
                        <input
                          className="form-input"
                          placeholder="Contains"
                          value={searchName}
                          onChange={e => setSearchName(e.target.value)}
                          style={{ fontSize: '11px', padding: '2px 6px', height: 22 }}
                        />
                      </th>
                      <th style={{ padding: '3px 6px' }}>
                        <input
                          className="form-input"
                          placeholder="Contains"
                          value={searchCamId}
                          onChange={e => setSearchCamId(e.target.value)}
                          style={{ fontSize: '11px', padding: '2px 6px', height: 22 }}
                        />
                      </th>
                      <th style={{ padding: '3px 6px' }}>
                        <input
                          className="form-input"
                          placeholder="Contains"
                          value={searchRule}
                          onChange={e => setSearchRule(e.target.value)}
                          style={{ fontSize: '11px', padding: '2px 6px', height: 22 }}
                        />
                      </th>
                      <th style={{ padding: '3px 6px' }}></th>
                      <th style={{ padding: '3px 6px' }}></th>
                      <th style={{ padding: '3px 6px' }}></th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredCameras.map((cam, idx) => {
                      const isSelected = selectedRowIds.has(cam.id);
                      const modelList = cam.model_ids && cam.model_ids.length > 0
                        ? cam.model_ids
                        : ['person_vehicle', 'face_detection'];
                      const ruleIds = cam.selected_model_ids ?? [...new Set([...modelList, 'door_state'])];
                      const activeRules = ruleIds.map(mid => AI_RULE_CATALOG.find(r => r.id === mid) || { id: mid, name: mid, icon: '⚙️' });
                      const zonesCount = (cam.zones || []).length;
                      const tripwiresCount = (cam.tripwires || []).length;
                      const mon = cam.monitoring;
                      const isArmed = cam.monitoring_active !== false;

                      return (
                        <tr
                          key={cam.id}
                          style={{
                            background: isSelected ? 'rgba(59, 130, 246, 0.08)' : (idx % 2 === 0 ? 'rgba(255,255,255,0.015)' : 'transparent'),
                            borderBottom: '1px solid var(--border-subtle)',
                            transition: 'background 0.15s ease',
                          }}
                        >
                          <td style={{ padding: '4px 8px' }}>
                            <input
                              type="checkbox"
                              checked={isSelected}
                              onChange={(e) => {
                                const next = new Set(selectedRowIds);
                                if (e.target.checked) next.add(cam.id);
                                else next.delete(cam.id);
                                setSelectedRowIds(next);
                              }}
                            />
                          </td>
                          <td style={{ padding: '4px 8px', color: 'var(--text-primary)', fontWeight: 500 }}>
                            {cam.site_name || displaySiteName}
                          </td>
                          <td style={{ padding: '4px 8px', color: 'var(--text-muted)' }}>
                            {cam.unit_id || displayUnitId}
                          </td>
                          <td style={{ padding: '4px 8px', fontWeight: 600, color: 'var(--text-primary)' }}>
                            {cam.name}
                          </td>
                          <td style={{ padding: '4px 8px' }}>
                            <button
                              type="button"
                              onClick={() => {
                                setSelectedCamId(cam.id);
                                setActiveCameraData(JSON.parse(JSON.stringify(cam)));
                                setView('camera_rules');
                              }}
                              style={{
                                border: 'none',
                                background: 'transparent',
                                color: 'var(--accent-blue)',
                                textDecoration: 'underline',
                                cursor: 'pointer',
                                fontWeight: 700,
                                fontSize: '12px',
                                padding: 0,
                              }}
                              title="Click to view AI configurations for this camera"
                            >
                              {cam.id}
                            </button>
                          </td>
                          <td style={{ padding: '4px 8px' }}>
                            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                              {activeRules.map(r => (
                                <span
                                  key={r.id}
                                  className="chip chip--blue"
                                  style={{ fontSize: '10px', padding: '1px 6px', fontWeight: 500 }}
                                  title={r.description || r.name}
                                >
                                  {r.icon} {r.name}{r.cameraCalibration && ` · ${doorLabel(cam)}`}
                                </span>
                              ))}
                            </div>
                          </td>
                          <td style={{ padding: '4px 8px', whiteSpace: 'nowrap' }}>
                            <span className="chip chip--gray" style={{ fontSize: '10px' }}>
                              {zonesCount} zone{zonesCount !== 1 ? 's' : ''} • {tripwiresCount} line{tripwiresCount !== 1 ? 's' : ''}
                            </span>
                          </td>
                          <td style={{ padding: '4px 8px', whiteSpace: 'nowrap' }}>
                            {mon && mon.enabled && mon.windows && mon.windows.length > 0 ? (
                              <span
                                className={`chip ${isArmed ? 'chip--green' : 'chip--yellow'}`}
                                style={{ fontSize: '10px', padding: '2px 6px' }}
                                title={isArmed ? 'Active and monitoring right now' : 'Currently outside monitoring hours'}
                              >
                                {isArmed ? '🟢 Armed' : '🟡 Standby'} ({mon.windows[0].start} - {mon.windows[0].end})
                              </span>
                            ) : (
                              <span className="chip chip--green" style={{ fontSize: '10px', padding: '2px 6px' }}>
                                🟢 24x7 Continuous
                              </span>
                            )}
                          </td>
                          <td style={{ padding: '4px 8px', textAlign: 'right', whiteSpace: 'nowrap' }}>
                            <button
                              type="button"
                              className="btn btn-secondary btn-xs"
                              onClick={() => {
                                setSelectedCamId(cam.id);
                                setActiveCameraData(JSON.parse(JSON.stringify(cam)));
                                setView('camera_rules');
                              }}
                              style={{ fontSize: '11px', padding: '3px 8px' }}
                            >
                              ⚙️ Configure
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Bottom bulk action buttons matching Screenshot 1 */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 8 }}>
                <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                  Selected {selectedRowIds.size} of {filteredCameras.length} camera(s)
                </div>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={selectedRowIds.size === 0}
                    onClick={() => {
                      if (window.confirm(`Reset AI configuration for ${selectedRowIds.size} camera(s)?`)) {
                        selectedRowIds.forEach(id => {
                          const c = cameras.find(cam => cam.id === id);
                          if (c) handleSaveCameraConfig({ ...c, model_ids: null, zones: [], tripwires: [] });
                        });
                        setSelectedRowIds(new Set());
                      }
                    }}
                    style={{ fontSize: '12px' }}
                  >
                    Remove AI Configuration
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      if (cameras.length > 0) {
                        setSelectedCamId(cameras[0].id);
                        setActiveCameraData(JSON.parse(JSON.stringify(cameras[0])));
                        setView('camera_rules');
                      }
                    }}
                    style={{ fontSize: '12px', padding: '6px 14px' }}
                  >
                    Add AI Configuration
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* ==================================================================== */}
          {/* VIEW 2: PER-CAMERA AI CONFIGURATIONS LIST (SCREENSHOT 2)               */}
          {/* ==================================================================== */}
          {view === 'camera_rules' && currentCam && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              {/* Header card for the selected camera */}
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '12px 18px',
                  background: 'var(--bg-surface-raised)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-md)',
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
                  <span className="chip chip--cyan" style={{ fontSize: '12px', fontWeight: 700 }}>
                    {currentCam.id}
                  </span>
                  <div>
                    <h3 style={{ margin: 0, fontSize: '15px', color: 'var(--text-primary)' }}>
                      AI configurations • {currentCam.name}
                    </h3>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      Site: {currentCam.site_name || displaySiteName} • Unit: {currentCam.unit_id || displayUnitId} • {currentCam.processing_fps || 5} FPS Detection • {currentCam.enabled ? 'Enabled' : 'Disabled'}
                    </div>
                  </div>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setSelectedRuleId('person_vehicle');
                      setEditorTab('roi');
                      setView('rule_editor');
                    }}
                    style={{ fontSize: '12px' }}
                  >
                    📐 Edit ROI & Tripwires ({(currentCam.zones?.length || 0) + (currentCam.tripwires?.length || 0)})
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      setSelectedRuleId('person_vehicle');
                      setEditorTab('monitoring');
                      setView('rule_editor');
                    }}
                    style={{ fontSize: '12px' }}
                  >
                    🕒 Monitoring Hours
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      setSelectedRuleId('person_vehicle');
                      setEditorTab('model');
                      setView('rule_editor');
                    }}
                    style={{ fontSize: '12px' }}
                  >
                    + Add AI Rule
                  </button>
                </div>
              </div>

              {/* Table of active AI rules matching Screenshot 2 */}
              <div style={{ overflowX: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 'var(--radius-md)' }}>
                <table className="lcs-table" style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px' }}>
                  <thead>
                    <tr style={{ background: 'var(--bg-table)', color: 'var(--text-primary)', textAlign: 'left', fontWeight: 600 }}>
                      <th style={{ padding: '5px 8px' }}>Camera ID ↑</th>
                      <th style={{ padding: '5px 8px' }}>Rule Name ↑</th>
                      <th style={{ padding: '5px 8px' }}>Id ↑</th>
                      <th style={{ padding: '5px 8px' }}>Version ↑</th>
                      <th style={{ padding: '5px 8px' }}>Algorithm / Engine</th>
                      <th style={{ padding: '5px 8px' }}>ROI Scope</th>
                      <th style={{ padding: '5px 8px' }}>Schedule</th>
                      <th style={{ padding: '5px 8px', textAlign: 'right' }}>Action ↑</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ...(
                      (currentCam.model_ids && currentCam.model_ids.length > 0)
                        ? currentCam.model_ids
                        : ['person_vehicle', 'face_detection']
                      ).filter(mid => mid !== 'door_state'),
                      'door_state',
                    ].map((mid, idx) => {
                      const rule = AI_RULE_CATALOG.find(r => r.id === mid) || {
                        id: mid,
                        name: mid,
                        version: '1.0',
                        icon: '⚙️',
                        type: 'Neural_Engine',
                        defaultThreshold: 0.5,
                      };

                      return (
                        <tr
                          key={rule.id}
                          style={{
                            background: idx % 2 === 0 ? 'rgba(255,255,255,0.015)' : 'transparent',
                            borderBottom: '1px solid var(--border-subtle)',
                          }}
                        >
                          <td style={{ padding: '4px 8px', fontWeight: 600, color: 'var(--accent-cyan)' }}>
                            {currentCam.id}
                          </td>
                          <td style={{ padding: '4px 8px', fontWeight: 600, color: 'var(--text-primary)' }}>
                            <span style={{ marginRight: 6 }}>{rule.icon}</span>
                            {rule.name}{rule.cameraCalibration && ` · ${doorLabel(currentCam)}`}
                          </td>
                          <td style={{ padding: '4px 8px', color: 'var(--text-muted)', fontFamily: 'monospace' }}>
                            {rule.id}-1.0
                          </td>
                          <td style={{ padding: '4px 8px', color: 'var(--text-secondary)' }}>
                            {rule.version}
                          </td>
                          <td style={{ padding: '4px 8px', color: 'var(--text-muted)' }}>
                            <span className="chip chip--gray" style={{ fontSize: '10px' }}>
                              {engineLabel(rule.id)}
                            </span>
                          </td>
                          <td style={{ padding: '4px 8px' }}>
                            {rule.cameraCalibration ? 'Door / shutter region' : currentCam.zones && currentCam.zones.length > 0 ? (
                              <span className="chip chip--purple" style={{ fontSize: '10px' }}>
                                {currentCam.zones.length} Polygon Zone(s)
                              </span>
                            ) : (
                              <span className="chip chip--gray" style={{ fontSize: '10px' }}>
                                Full Frame ROI
                              </span>
                            )}
                          </td>
                          <td style={{ padding: '4px 8px' }}>
                            <span className="chip chip--green" style={{ fontSize: '10px' }}>
                              {currentCam.monitoring?.enabled ? 'Armed Schedule' : '24x7 Active'}
                            </span>
                          </td>
                          <td style={{ padding: '4px 8px', textAlign: 'right' }}>
                            {rule.cameraCalibration ? <button type="button" className="btn btn-secondary btn-xs"
                              onClick={() => setShowDoorSetup(!showDoorSetup)}>{showDoorSetup ? 'Hide setup' : 'Configure regions'}</button> : <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 6 }}>
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                onClick={() => {
                                  setSelectedRuleId(rule.id);
                                  setView('rule_editor');
                                }}
                                title="Edit this rule, ROI and schedule"
                                style={{ padding: '2px 6px', color: 'var(--accent-blue)' }}
                              >
                                ✏️
                              </button>
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                onClick={() => {
                                  if (window.confirm(`Remove rule '${rule.name}' from ${currentCam.id}?`)) {
                                    handleToggleRule(rule.id);
                                  }
                                }}
                                title="Remove this rule from camera"
                                style={{ padding: '2px 6px', color: 'var(--accent-red)' }}
                              >
                                🗑️
                              </button>
                            </div>}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Add Rule Quick Badges */}
              {showDoorSetup && (
                <div style={{ display: 'grid', gap: 10 }}>
                  {['door', 'door2', 'shutter', 'shutter2'].map(kind => <DoorCameraSettings key={`${currentCam.id}-${kind}`}
                    kind={kind} camera={currentCam} showToast={showToast}
                    onChange={fields => setActiveCameraData(prev => ({ ...(prev || currentCam), ...fields }))} />)}
                </div>
              )}
              <div
                style={{
                  padding: '16px',
                  background: 'rgba(255, 255, 255, 0.02)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 'var(--radius-md)',
                }}
              >
                <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: 8 }}>
                  Available AI Rules for this Device (Click to enable/disable on {currentCam.id}):
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                  <button type="button" className="chip chip--blue" onClick={() => setShowDoorSetup(!showDoorSetup)}>
                    Door &amp; shutter open / close · {doorLabel(currentCam)}
                  </button>
                  {AI_RULE_CATALOG.filter(r => !r.cameraCalibration).map(r => {
                    const isEnabled = (currentCam.model_ids || ['person_vehicle', 'face_detection']).includes(r.id);
                    return (
                      <button
                        key={r.id}
                        type="button"
                        onClick={() => handleToggleRule(r.id)}
                        className={`chip ${isEnabled ? 'chip--blue' : 'chip--gray'}`}
                        style={{
                          fontSize: '11px',
                          padding: '4px 10px',
                          cursor: 'pointer',
                          border: isEnabled ? '1px solid var(--accent-blue)' : '1px solid var(--border-subtle)',
                          background: isEnabled ? 'rgba(59, 130, 246, 0.2)' : 'transparent',
                        }}
                      >
                        {isEnabled ? '✓' : '+'} {r.icon} {r.name}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Save & Apply footer */}
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10, marginTop: 12 }}>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setView('overview')}
                >
                  Back to All Cameras
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => handleSaveCameraConfig()}
                  disabled={saving}
                >
                  {saving ? 'Saving...' : 'Save AI Configurations'}
                </button>
              </div>
            </div>
          )}

          {/* ==================================================================== */}
          {/* VIEW 3: COMPREHENSIVE RULE, ROI & MONITORING HOURS (SCREENSHOT 3)      */}
          {/* ==================================================================== */}
          {view === 'rule_editor' && currentCam && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              {/* Rule Editor Navigation Tabs */}
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 12,
                  borderBottom: '1px solid var(--border-subtle)',
                  paddingBottom: 8,
                }}
              >
                <button
                  type="button"
                  onClick={() => setEditorTab('model')}
                  className={`btn btn-sm ${editorTab === 'model' ? 'btn-primary' : 'btn-ghost'}`}
                  style={{ fontSize: '12px' }}
                >
                  1. Model & Rule Parameters
                </button>
                <button
                  type="button"
                  onClick={() => setEditorTab('roi')}
                  className={`btn btn-sm ${editorTab === 'roi' ? 'btn-primary' : 'btn-ghost'}`}
                  style={{ fontSize: '12px' }}
                >
                  Detection ROI & tripwires
                </button>
                <button type="button" onClick={() => setEditorTab('door-roi')}
                  className={`btn btn-sm ${editorTab === 'door-roi' ? 'btn-primary' : 'btn-ghost'}`}>
                  Door / shutter ROI
                </button>
                <button
                  type="button"
                  onClick={() => setEditorTab('monitoring')}
                  className={`btn btn-sm ${editorTab === 'monitoring' ? 'btn-primary' : 'btn-ghost'}`}
                  style={{ fontSize: '12px' }}
                >
                  3. Monitoring Hours & Armed Schedule
                </button>
                <button
                  type="button"
                  onClick={() => setEditorTab('json')}
                  className={`btn btn-sm ${editorTab === 'json' ? 'btn-primary' : 'btn-ghost'}`}
                  style={{ fontSize: '12px' }}
                >
                  4. Paste JSON to Auto-Fill
                </button>
              </div>

              {/* ── SUB-TAB 1: MODEL & RULE PARAMETERS ────────────────────────── */}
              {editorTab === 'model' && (
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 16 }}>
                  {/* Card 1: Rule Details */}
                  <div className="glass-card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
                    <h4 style={{ margin: 0, fontSize: '14px', color: 'var(--accent-blue)' }}>Rule Identity & Engine</h4>

                    <div className="form-group">
                      <label className="form-label">Rule Name</label>
                      <input
                        className="form-input"
                        value={selectedRuleId ? (AI_RULE_CATALOG.find(r => r.id === selectedRuleId)?.name || selectedRuleId) : 'CameraAngleChange'}
                        readOnly
                      />
                    </div>

                    <div className="form-group">
                      <label className="form-label">Selected Model Slot</label>
                      <select
                        className="form-select"
                        value={selectedRuleId || 'person_vehicle'}
                        onChange={e => setSelectedRuleId(e.target.value)}
                      >
                        {AI_RULE_CATALOG.filter(r => !r.cameraCalibration).map(r => (
                          <option key={r.id} value={r.id}>
                            {r.icon} {r.name} ({r.type})
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="form-group">
                      <label className="form-label">Processing FPS Limit: {currentCam.processing_fps || 5} FPS</label>
                      <input
                        type="range"
                        className="form-range"
                        min="1"
                        max="25"
                        step="1"
                        value={currentCam.processing_fps || 5}
                        onChange={e => setActiveCameraData(prev => ({ ...prev, processing_fps: Number(e.target.value) }))}
                      />
                    </div>

                    <div className="form-group">
                      <label className="form-label">
                        <input
                          type="checkbox"
                          checked={currentCam.privacy_blur || false}
                          onChange={e => setActiveCameraData(prev => ({ ...prev, privacy_blur: e.target.checked }))}
                          style={{ marginRight: 6 }}
                        />
                        Privacy Blur (Gaussian-blur non-event bystanders in snapshots)
                      </label>
                    </div>

                    <div className="form-group">
                      <label className="form-label">Scene Environment Profile</label>
                      <select
                        className="form-select"
                        value={currentCam.scene_profile || 'custom'}
                        onChange={e => setActiveCameraData(prev => ({ ...prev, scene_profile: e.target.value }))}
                      >
                        <option value="custom">Custom (no auto-filter)</option>
                        <option value="indoor">Indoor Room / Office (suppress traffic classes)</option>
                        <option value="outdoor_gate">Outdoor Gate / Driveway (vehicles + ALPR)</option>
                        <option value="warehouse">Warehouse / Storage (suppress wildlife classes)</option>
                      </select>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                      <div className="form-group" style={{ margin: 0 }}>
                        <label className="form-label">Max Person Capacity (0 = global)</label>
                        <input
                          type="number"
                          className="form-input"
                          min="0"
                          max="200"
                          value={currentCam.max_person_capacity || 0}
                          onChange={e => setActiveCameraData(prev => ({ ...prev, max_person_capacity: Number(e.target.value) || 0 }))}
                        />
                      </div>
                      <div className="form-group" style={{ margin: 0 }}>
                        <label className="form-label">Inactivity Wellness Alert (s)</label>
                        <input
                          type="number"
                          className="form-input"
                          min="0"
                          max="86400"
                          step="10"
                          value={currentCam.no_motion_alert_seconds || 0}
                          onChange={e => setActiveCameraData(prev => ({ ...prev, no_motion_alert_seconds: Number(e.target.value) || 0 }))}
                        />
                      </div>
                    </div>

                    {(currentCam.exclusion_boxes?.length || 0) > 0 && (
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '11px', color: 'var(--text-secondary)' }}>
                        <span>Suppressed clutter boxes: <strong>{currentCam.exclusion_boxes.length}</strong></span>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => setActiveCameraData(prev => ({ ...prev, exclusion_boxes: [] }))}
                        >
                          Clear Suppression Boxes
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Card 2: Centralized Model Thresholds */}
                  <div className="glass-card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10, background: 'rgba(6, 182, 212, 0.05)', border: '1px solid rgba(6, 182, 212, 0.2)' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span style={{ fontSize: '16px' }}>🎯</span>
                      <h4 style={{ margin: 0, fontSize: '13px', color: 'var(--accent-cyan)' }}>Detection Thresholds Managed in AI Models</h4>
                    </div>
                    <p style={{ margin: 0, fontSize: '11px', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                      Model sensitivity and detection confidence thresholds are standardized globally across cameras in the <strong>AI Models</strong> page. This ensures all cameras use consistent, calibrated detection parameters without fragmented per-page overrides.
                    </p>
                    <div className="form-group" style={{ marginTop: 4 }}>
                      <label className="form-label">Minimum Person Height Filter: {Math.round((currentCam.min_person_height_ratio || 0) * 100)}% of frame</label>
                      <input
                        type="range"
                        className="form-range"
                        min="0"
                        max="50"
                        step="5"
                        value={Math.round((currentCam.min_person_height_ratio || 0) * 100)}
                        onChange={e => setActiveCameraData(prev => ({ ...prev, min_person_height_ratio: Number(e.target.value) / 100 }))}
                      />
                      <span style={{ fontSize: '10.5px', color: 'var(--text-muted)' }}>Filters out tiny background objects below this height ratio to prevent distant false positives.</span>
                    </div>
                  </div>

                  {/* Card 3: Target Classes Whitelist */}
                  <div className="glass-card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <h4 style={{ margin: 0, fontSize: '14px', color: 'var(--accent-green)' }}>Alert Trigger Whitelist Classes</h4>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      Only detections matching checked classes will raise intrusion events and dispatch notifications:
                    </div>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, maxHeight: 180, overflowY: 'auto' }}>
                      {[
                        'person', 'car', 'motorcycle', 'truck', 'bus', 'bicycle',
                        'helmet', 'safety vest', 'gloves', 'mask',
                        'falldown', 'slip_and_fall', 'gun', 'knife',
                        'fire', 'smoke', 'CameraAngleChange', 'CameraCovered',
                        'Litter', 'Spill'
                      ].map(cls => {
                        const allowed = currentCam.allowed_classes || ['person', 'car', 'motorcycle', 'truck', 'bus', 'bicycle'];
                        const isChecked = allowed.includes(cls);
                        return (
                          <label key={cls} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '11px', cursor: 'pointer' }}>
                            <input
                              type="checkbox"
                              checked={isChecked}
                              onChange={e => {
                                let updated;
                                if (e.target.checked) updated = [...allowed, cls];
                                else updated = allowed.filter(c => c !== cls);
                                setActiveCameraData(prev => ({ ...prev, allowed_classes: updated }));
                              }}
                            />
                            {cls}
                          </label>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {/* ── SUB-TAB 2: ROI (REGION OF INTEREST) CANVAS & TRIPWIRES ───── */}
              {editorTab === 'roi' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span style={{ fontSize: '12px', fontWeight: 600 }}>Drawing Mode:</span>
                      <button
                        type="button"
                        className={`btn btn-xs ${drawingMode === 'polygon' ? 'btn-primary' : 'btn-ghost'}`}
                        onClick={() => { setDrawingMode('polygon'); setWirePoints([]); }}
                      >
                        🟢 Inclusion Polygon ROI
                      </button>
                      <button
                        type="button"
                        className={`btn btn-xs ${drawingMode === 'exclusion' ? 'btn-primary' : 'btn-ghost'}`}
                        onClick={() => { setDrawingMode('exclusion'); setWirePoints([]); }}
                      >
                        🔴 Exclusion Polygon ROI
                      </button>
                      <button
                        type="button"
                        className={`btn btn-xs ${drawingMode === 'tripwire' ? 'btn-primary' : 'btn-ghost'}`}
                        onClick={() => { setDrawingMode('tripwire'); setDrawingPoints([]); }}
                      >
                        ↔️ Tripwire Line
                      </button>

                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => { setFrameTimestamp(Date.now()); setFrameError(false); }}
                        title="Capture a new still frame from the camera stream"
                        style={{ display: 'flex', alignItems: 'center', gap: 4 }}
                      >
                        🔄 Refresh Frame
                      </button>
                    </div>

                    <div style={{ display: 'flex', gap: 6 }}>
                      {drawingMode === 'tripwire' && (
                        <label>
                          Alert direction{' '}
                          <select value={wireDirection} onChange={e => setWireDirection(e.target.value)} disabled={saving}>
                            {TRIPWIRE_DIRECTIONS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                          </select>
                        </label>
                      )}
                      {(drawingPoints.length > 0 || wirePoints.length > 0) && (
                        <button
                          type="button"
                          className="btn btn-secondary btn-xs"
                          onClick={() => { setDrawingPoints([]); setWirePoints([]); }}
                        >
                          Clear Current Drawing
                        </button>
                      )}
                      {drawingPoints.length >= 3 && (
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          onClick={handleSaveZone}
                        >
                          ✓ Save Polygon Zone ({drawingPoints.length} pts)
                        </button>
                      )}
                      {wirePoints.length === 2 && (
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          onClick={handleSaveTripwire}
                          disabled={saving}
                        >
                          ✓ Save Tripwire Line
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Interactive Camera Canvas Backdrop with 1:1 Aspect-Ratio Mapping */}
                  <div
                    ref={containerRef}
                    style={{
                      position: 'relative',
                      width: '100%',
                      background: '#090d16',
                      borderRadius: 'var(--radius-md)',
                      overflow: 'hidden',
                      border: '2px solid var(--border-primary)',
                      cursor: 'crosshair',
                      userSelect: 'none',
                      lineHeight: 0,
                    }}
                    onClick={handleCanvasClick}
                    onContextMenu={event => {
                      if (drawingMode === 'tripwire') return;
                      event.preventDefault();
                      if (drawingPoints.length >= 3) handleSaveZone();
                    }}
                  >
                    {/* Live or Static Camera Frame */}
                    <img
                      ref={imgRef}
                      src={frameUrl}
                      alt="Camera Frame"
                      style={{
                        width: '100%',
                        height: 'auto',
                        display: 'block',
                        pointerEvents: 'none',
                      }}
                      onLoad={() => setFrameError(false)}
                      onError={() => setFrameError(true)}
                    />

                    {/* SVG Drawing Layer */}
                    <svg
                      ref={svgRef}
                      viewBox="0 0 1000 1000"
                      preserveAspectRatio="none"
                      style={{
                        position: 'absolute',
                        top: 0,
                        left: 0,
                        width: '100%',
                        height: '100%',
                        pointerEvents: 'none',
                      }}
                    >
                      {/* Existing Saved Zones */}
                      {(activeCameraData?.zones || []).map(z => {
                        const isExclusion = z.type === 'exclusion';
                        const ptsString = (z.points || []).map(p => `${p[0] * 1000},${p[1] * 1000}`).join(' ');
                        return (
                          <g key={z.id}>
                            <polygon
                              points={ptsString}
                              fill={isExclusion ? 'rgba(239, 68, 68, 0.25)' : 'rgba(59, 130, 246, 0.25)'}
                              stroke={isExclusion ? 'var(--accent-red)' : 'var(--accent-blue)'}
                              strokeWidth="3"
                            />
                            {z.points?.[0] && (
                              <text
                                x={z.points[0][0] * 1000 + 10}
                                y={z.points[0][1] * 1000 + 20}
                                fill="#ffffff"
                                fontSize="24"
                                fontWeight="bold"
                              >
                                {z.name} ({z.type})
                              </text>
                            )}
                          </g>
                        );
                      })}

                      {/* Existing Saved Tripwires */}
                      {(activeCameraData?.tripwires || []).map(tw => {
                        if (!tw.line || tw.line.length < 2) return null;
                        const [p1, p2] = tw.line;
                        return (
                          <g key={tw.id}>
                            <line
                              x1={p1[0] * 1000}
                              y1={p1[1] * 1000}
                              x2={p2[0] * 1000}
                              y2={p2[1] * 1000}
                              stroke="var(--accent-amber)"
                              strokeWidth="4"
                              strokeDasharray="8 4"
                            />
                            {tw.enabled !== false && (
                              <TripwireArrows start={p1} end={p2} direction={tw.direction} color="var(--accent-amber)" />
                            )}
                            <text
                              x={(p1[0] + p2[0]) * 500}
                              y={(p1[1] + p2[1]) * 500 - 10}
                              fill="var(--accent-amber)"
                              fontSize="22"
                              fontWeight="bold"
                            >
                              {tw.name} ({tw.direction})
                            </text>
                          </g>
                        );
                      })}

                      {/* Active Drawing Points for Polygon */}
                      {drawingPoints.length > 0 && (
                        <g>
                          <polygon
                            points={drawingPoints.map(p => `${p[0] * 1000},${p[1] * 1000}`).join(' ')}
                            fill={drawingMode === 'exclusion' ? 'rgba(239, 68, 68, 0.3)' : 'rgba(16, 185, 129, 0.3)'}
                            stroke={drawingMode === 'exclusion' ? 'var(--accent-red)' : 'var(--accent-green)'}
                            strokeWidth="3"
                          />
                          {drawingPoints.map((p, i) => (
                            <circle
                              key={i}
                              cx={p[0] * 1000}
                              cy={p[1] * 1000}
                              r="8"
                              fill="#ffffff"
                              stroke="var(--accent-green)"
                              strokeWidth="3"
                            />
                          ))}
                        </g>
                      )}

                      {/* Active Drawing Points for Tripwire */}
                      {wirePoints.length > 0 && (
                        <g>
                          {wirePoints.length === 2 && (
                            <>
                            <line
                              x1={wirePoints[0][0] * 1000}
                              y1={wirePoints[0][1] * 1000}
                              x2={wirePoints[1][0] * 1000}
                              y2={wirePoints[1][1] * 1000}
                              stroke="var(--accent-yellow)"
                              strokeWidth="4"
                            />
                            <TripwireArrows start={wirePoints[0]} end={wirePoints[1]} direction={wireDirection} color="var(--accent-yellow)" />
                            </>
                          )}
                          {wirePoints.map((p, i) => (
                            <circle
                              key={i}
                              cx={p[0] * 1000}
                              cy={p[1] * 1000}
                              r="8"
                              fill="var(--accent-yellow)"
                              stroke="#000"
                              strokeWidth="2"
                            />
                          ))}
                        </g>
                      )}
                    </svg>

                    <div
                      style={{
                        position: 'absolute',
                        bottom: 8,
                        left: 8,
                        background: 'rgba(0, 0, 0, 0.7)',
                        borderRadius: 4,
                        padding: '3px 8px',
                        fontSize: '11px',
                        color: '#f8fafc',
                      }}
                    >
                      Click to place points • {drawingMode === 'tripwire' ? 'Need 2 endpoints' : `${drawingPoints.length} points plotted`}
                    </div>

                    {frameError && (
                      <div
                        style={{
                          position: 'absolute',
                          inset: 0,
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          justifyContent: 'center',
                          background: 'rgba(9, 13, 22, 0.85)',
                          color: '#94a3b8',
                          gap: 10,
                          pointerEvents: 'auto',
                          lineHeight: 1.4,
                          textAlign: 'center',
                          padding: 16,
                        }}
                      >
                        <span style={{ fontSize: '13px', fontWeight: 600, color: 'var(--text-primary)' }}>⚠️ Live Frame Waiting for Camera Stream</span>
                        <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>The camera stream is starting up or temporarily idle. You can still plot points or click retry.</span>
                        <button
                          type="button"
                          className="btn btn-xs btn-primary"
                          onClick={(e) => { e.stopPropagation(); setFrameTimestamp(Date.now()); setFrameError(false); }}
                        >
                          🔄 Retry Fetching Frame
                        </button>
                      </div>
                    )}
                  </div>

                  {/* Saved Zones & Tripwires List */}
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
                    <div className="glass-card" style={{ padding: 12 }}>
                      <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: 6 }}>
                        Polygon ROI Zones ({(activeCameraData?.zones || []).length})
                      </div>
                      {(activeCameraData?.zones || []).length === 0 ? (
                        <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>No polygon zones. Entire camera view is monitored.</div>
                      ) : (
                        (activeCameraData?.zones || []).map(z => (
                          <div
                            key={z.id}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              padding: '4px 8px',
                              background: 'rgba(255,255,255,0.03)',
                              borderRadius: 4,
                              marginBottom: 4,
                              fontSize: '11px',
                            }}
                          >
                            <span>
                              <strong>{z.name}</strong> ({z.type}) • {z.points?.length || 0} pts
                            </span>
                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              onClick={() => handleDeleteZone(z.id)}
                              style={{ color: 'var(--accent-red)', padding: '2px 4px' }}
                            >
                              🗑️
                            </button>
                          </div>
                        ))
                      )}
                    </div>

                    <div className="glass-card" style={{ padding: 12 }}>
                      <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--text-primary)', marginBottom: 6 }}>
                        Directional Tripwires ({(activeCameraData?.tripwires || []).length})
                      </div>
                      {(activeCameraData?.tripwires || []).length === 0 ? (
                        <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>No tripwires drawn.</div>
                      ) : (
                        (activeCameraData?.tripwires || []).map(tw => (
                          <div
                            key={tw.id}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              padding: '4px 8px',
                              background: 'rgba(255,255,255,0.03)',
                              borderRadius: 4,
                              marginBottom: 4,
                              fontSize: '11px',
                            }}
                          >
                            <span>
                              <strong>{tw.name}</strong> • Crossing: {tw.direction}
                            </span>
                            <select
                              aria-label={`Alert direction for ${tw.name}`}
                              value={tw.direction || 'both'}
                              disabled={saving}
                              onChange={e => handleSaveCameraConfig(currentCam, {
                                tripwires: currentCam.tripwires.map(wire => wire.id === tw.id ? { ...wire, direction: e.target.value } : wire),
                              })}
                            >
                              {TRIPWIRE_DIRECTIONS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                            </select>
                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              onClick={() => handleDeleteTripwire(tw.id)}
                              disabled={saving}
                              style={{ color: 'var(--accent-red)', padding: '2px 4px' }}
                            >
                              🗑️
                            </button>
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* ── SUB-TAB 3: MONITORING HOURS & SCHEDULE ────────────────────── */}
              {editorTab === 'door-roi' && (
                <div style={{ display: 'grid', gap: 10 }}>
                  {['door', 'door2', 'shutter', 'shutter2'].map(kind => <DoorCameraSettings key={`${currentCam.id}-${kind}`}
                    kind={kind} camera={currentCam} showToast={showToast}
                    onChange={fields => setActiveCameraData(prev => ({ ...(prev || currentCam), ...fields }))} />)}
                </div>
              )}
              {editorTab === 'monitoring' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                  {/* Enable Schedule Toggle & Presets */}
                  <div className="glass-card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <div>
                        <h4 style={{ margin: 0, fontSize: '14px', color: 'var(--text-primary)' }}>
                          Monitoring Hours & Armed Schedule
                        </h4>
                        <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          Outside configured monitoring windows, AI alerts and siren triggers are suppressed.
                        </div>
                      </div>
                      <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', fontSize: '13px', fontWeight: 600 }}>
                        <input
                          type="checkbox"
                          checked={activeCameraData?.monitoring?.enabled || false}
                          onChange={e => setActiveCameraData(prev => ({
                            ...prev,
                            monitoring: {
                              ...(prev?.monitoring || { timezone: 'Asia/Kolkata', windows: [] }),
                              enabled: e.target.checked,
                            },
                          }))}
                        />
                        Enable Monitoring Schedule
                      </label>
                    </div>

                    {/* Schedule Quick Presets matching enterprise CCTV NVR */}
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 4 }}>
                      {MONITORING_PRESETS.map(p => (
                        <button
                          key={p.key}
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => handleSelectPresetSchedule(p)}
                          style={{ fontSize: '11px', padding: '6px 12px' }}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Active Schedule Windows List */}
                  {activeCameraData?.monitoring?.enabled && (
                    <div className="glass-card" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: '13px', fontWeight: 700, color: 'var(--accent-blue)' }}>
                          Active Armed Windows ({(activeCameraData?.monitoring?.windows || []).length})
                        </span>
                        <button
                          type="button"
                          className="btn btn-secondary btn-xs"
                          onClick={() => {
                            setActiveCameraData(prev => ({
                              ...prev,
                              monitoring: {
                                ...(prev?.monitoring || {}),
                                windows: [
                                  ...(prev?.monitoring?.windows || []),
                                  { days: [0, 1, 2, 3, 4], start: '09:00', end: '18:00' },
                                ],
                              },
                            }));
                          }}
                        >
                          + Add Window
                        </button>
                      </div>

                      {(activeCameraData?.monitoring?.windows || []).map((win, idx) => (
                        <div
                          key={idx}
                          style={{
                            padding: 12,
                            background: 'rgba(255,255,255,0.02)',
                            border: '1px solid var(--border-subtle)',
                            borderRadius: 'var(--radius-sm)',
                            display: 'flex',
                            flexDirection: 'column',
                            gap: 10,
                          }}
                        >
                          {/* Weekdays checkboxes */}
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                            <span style={{ fontSize: '11px', color: 'var(--text-muted)', width: 60 }}>Days:</span>
                            {WEEKDAY_NAMES.map((dName, dayIdx) => {
                              const isDayActive = (win.days || []).includes(dayIdx);
                              return (
                                <button
                                  key={dName}
                                  type="button"
                                  onClick={() => {
                                    const nextDays = isDayActive
                                      ? win.days.filter(d => d !== dayIdx)
                                      : [...win.days, dayIdx];
                                    const nextWins = [...activeCameraData.monitoring.windows];
                                    nextWins[idx] = { ...win, days: nextDays };
                                    setActiveCameraData(prev => ({
                                      ...prev,
                                      monitoring: { ...prev.monitoring, windows: nextWins },
                                    }));
                                  }}
                                  className={`chip ${isDayActive ? 'chip--blue' : 'chip--gray'}`}
                                  style={{
                                    fontSize: '11px',
                                    padding: '3px 8px',
                                    cursor: 'pointer',
                                    fontWeight: isDayActive ? 700 : 400,
                                  }}
                                >
                                  {dName}
                                </button>
                              );
                            })}
                          </div>

                          {/* Times (From - To) */}
                          <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>From:</span>
                              <input
                                type="time"
                                className="form-input"
                                value={win.start}
                                onChange={e => {
                                  const nextWins = [...activeCameraData.monitoring.windows];
                                  nextWins[idx] = { ...win, start: e.target.value };
                                  setActiveCameraData(prev => ({
                                    ...prev,
                                    monitoring: { ...prev.monitoring, windows: nextWins },
                                  }));
                                }}
                                style={{ width: 110, fontSize: '12px', padding: '3px 6px' }}
                              />
                            </div>

                            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Until:</span>
                              <input
                                type="time"
                                className="form-input"
                                value={win.end}
                                onChange={e => {
                                  const nextWins = [...activeCameraData.monitoring.windows];
                                  nextWins[idx] = { ...win, end: e.target.value };
                                  setActiveCameraData(prev => ({
                                    ...prev,
                                    monitoring: { ...prev.monitoring, windows: nextWins },
                                  }));
                                }}
                                style={{ width: 110, fontSize: '12px', padding: '3px 6px' }}
                              />
                            </div>

                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              onClick={() => {
                                const nextWins = activeCameraData.monitoring.windows.filter((_, i) => i !== idx);
                                setActiveCameraData(prev => ({
                                  ...prev,
                                  monitoring: { ...prev.monitoring, windows: nextWins },
                                }));
                              }}
                              style={{ color: 'var(--accent-red)', marginLeft: 'auto' }}
                            >
                              Remove Window
                            </button>
                          </div>
                        </div>
                      ))}

                      {/* Timezone */}
                      <div className="form-group" style={{ maxWidth: 280 }}>
                        <label className="form-label">Camera Timezone</label>
                        <input
                          className="form-input"
                          value={activeCameraData?.monitoring?.timezone || 'Asia/Kolkata'}
                          onChange={e => setActiveCameraData(prev => ({
                            ...prev,
                            monitoring: { ...prev.monitoring, timezone: e.target.value },
                          }))}
                          style={{ fontSize: '12px' }}
                        />
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* ── SUB-TAB 4: PASTE JSON TO AUTO-FILL (SCREENSHOT 3) ──────────── */}
              {editorTab === 'json' && (
                <div className="glass-card" style={{ padding: 18, display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <h4 style={{ margin: 0, fontSize: '14px', color: 'var(--accent-blue)' }}>
                    Paste JSON to Auto-Fill Form
                  </h4>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    Paste normalized coordinates array <code>[[x, y], [x, y], ...]</code>, a Zone object, or a complete camera JSON configuration:
                  </div>

                  <textarea
                    className="form-input"
                    rows={8}
                    value={jsonPasteValue}
                    onChange={e => setJsonPasteValue(e.target.value)}
                    placeholder='Example: [[0.12, 0.23], [0.85, 0.23], [0.85, 0.88], [0.12, 0.88]]'
                    style={{ fontFamily: 'monospace', fontSize: '11px', resize: 'vertical' }}
                  />

                  {jsonPasteError && (
                    <div style={{ color: 'var(--accent-red)', fontSize: '11px' }}>
                      ✕ {jsonPasteError}
                    </div>
                  )}

                  <div style={{ display: 'flex', justifyContent: 'flex-start', gap: 8 }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={handleApplyJsonCoordinates}
                    >
                      Apply JSON Coordinates
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      onClick={() => { setJsonPasteValue(''); setJsonPasteError(''); }}
                    >
                      Clear
                    </button>
                  </div>
                </div>
              )}

              {/* Rule Editor Bottom Save Buttons matching Screenshot 3 */}
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'flex-end',
                  alignItems: 'center',
                  gap: 12,
                  borderTop: '1px solid var(--border-subtle)',
                  paddingTop: 16,
                }}
              >
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setView('camera_rules')}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    if (editorTab === 'roi' && drawingMode === 'tripwire' && wirePoints.length === 2) {
                      handleSaveTripwire();
                      return;
                    }
                    if (selectedRuleId && activeCameraData) {
                      const current = activeCameraData.model_ids != null
                        ? [...activeCameraData.model_ids]
                        : ['person_vehicle', 'face_detection'];
                      if (!current.includes(selectedRuleId)) {
                        const updated = {
                          ...activeCameraData,
                          model_ids: [...current, selectedRuleId],
                        };
                        setActiveCameraData(updated);
                        handleSaveCameraConfig(updated);
                        return;
                      }
                    }
                    handleSaveCameraConfig();
                  }}
                  disabled={saving}
                >
                  {saving ? 'Saving...' : 'SAVE ITEM'}
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
  );

  if (embedded) {
    return (
      <div style={{ width: '100%', display: 'flex', flexDirection: 'column' }}>
        {modalInner}
      </div>
    );
  }

  const modalBackdrop = (
    <div
      className="lcs-modal-backdrop"
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        right: 0,
        bottom: 0,
        width: '100vw',
        height: '100vh',
        background: 'rgba(3, 7, 18, 0.92)',
        backdropFilter: 'blur(12px)',
        zIndex: 999999,
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '20px',
        overflowY: 'auto',
      }}
      onClick={onClose}
    >
      {modalInner}
    </div>
  );

  return typeof document !== 'undefined' ? createPortal(modalBackdrop, document.body) : modalBackdrop;
}
