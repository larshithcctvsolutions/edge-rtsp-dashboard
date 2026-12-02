import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import EventViewer from "../components/EventViewer";
import { getSnapshotUrl, getMediaUrl } from "../config";

const errorDetail = (result, fallback) => (
  result?.detail?.message
  || (typeof result?.detail === "string" ? result.detail : null)
  || fallback
);

export default function People() {
  const [people, setPeople] = useState([]);
  const [status, setStatus] = useState(null);
  const [statusError, setStatusError] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [name, setName] = useState("");
  const [personId, setPersonId] = useState("");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [busy, setBusy] = useState(false);
  const [enrollMode, setEnrollMode] = useState("face"); // 'face' | 'body'
  const [search, setSearch] = useState("");
  const [activeTab, setActiveTab] = useState("roster"); // 'roster' | 'search' | 'unknown'
  const [unknownClusters, setUnknownClusters] = useState([]);
  const [unknownLoading, setUnknownLoading] = useState(false);
  const [unknownError, setUnknownError] = useState("");
  const [clusterThreshold, setClusterThreshold] = useState(0.38);
  const [minSightings, setMinSightings] = useState(1);
  const [namingCluster, setNamingCluster] = useState(null);
  const [selectedExistingPersonId, setSelectedExistingPersonId] = useState('');
  const [clusterName, setClusterName] = useState("");
  const [clusterBusy, setClusterBusy] = useState(false);
  const [selectedFaces, setSelectedFaces] = useState([]);
  const [clusterDays, setClusterDays] = useState(30);
  const [scanBusy, setScanBusy] = useState(false);
  const [scanMessage, setScanMessage] = useState("");
  const [lightbox, setLightbox] = useState(null); // { images: [{src,label,eventSrc}], index }
  const [lightboxZoom, setLightboxZoom] = useState(1);
  const [detectedFaces, setDetectedFaces] = useState([]);
  const [registerFaceIndexes, setRegisterFaceIndexes] = useState([]);
  const [faceNames, setFaceNames] = useState({});
  const [detectBusy, setDetectBusy] = useState(false);
  const [detectError, setDetectError] = useState("");
  const [managePerson, setManagePerson] = useState(null);
  const [editName, setEditName] = useState("");
  const [mergeTargetId, setMergeTargetId] = useState("");
  const [managerBusy, setManagerBusy] = useState(false);

  // Reverse Search State
  const [searchFile, setSearchFile] = useState(null);
  const [searchPreview, setSearchPreview] = useState(null);
  const [searchThreshold, setSearchThreshold] = useState(0.40);
  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState(null);
  const [searchError, setSearchError] = useState("");
  const [selectedViewerEventId, setSelectedViewerEventId] = useState(null);

  const refresh = async () => {
    try {
      const res = await fetch("/api/v1/persons");
      if (!res.ok) throw new Error("Unable to load people roster");
      const d = await res.json();
      const list = Array.isArray(d) ? d : [];
      setPeople(list);
      return list;
    } catch (err) {
      setError(err.message);
      return null;
    }
  };

  const loadStatus = () => {
    setStatusError("");
    return fetch("/api/v1/persons/status")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setStatus)
      .catch((err) => {
        setStatusError(err.message || "Face engine status unavailable");
      });
  };

  useEffect(() => {
    refresh();
    loadStatus();
  }, []);

  const previewUrlRef = useRef(null);
  const searchPreviewRef = useRef(null);
  useEffect(() => {
    previewUrlRef.current = previewUrl;
    searchPreviewRef.current = searchPreview;
  }, [previewUrl, searchPreview]);
  useEffect(() => () => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    if (searchPreviewRef.current) URL.revokeObjectURL(searchPreviewRef.current);
  }, []);

  const detectFacesInFile = async (f) => {
    if (!f) return;
    setDetectBusy(true);
    setDetectError("");
    setDetectedFaces([]);
    setRegisterFaceIndexes([]);
    setFaceNames({});
    const data = new FormData();
    data.append("image", f);
    try {
      const res = await fetch("/api/v1/persons/faces/detect", { method: "POST", body: data });
      const result = await res.json();
      if (!res.ok) throw new Error(errorDetail(result, "Unable to detect faces in this photo"));
      const faces = Array.isArray(result.faces) ? result.faces : [];
      setDetectedFaces(faces);
      if (faces.length) {
        const best = faces.reduce((a, b) => (b.score > a.score ? b : a));
        setRegisterFaceIndexes([best.index]);
      } else {
        setDetectError("No clear face was found. Use a closer photo, or switch to Body / Side Profile.");
      }
    } catch (err) {
      setDetectError(err.message);
    } finally {
      setDetectBusy(false);
    }
  };

  const handleFileChange = (e) => {
    const f = e.target.files?.[0];
    setPreviewUrl(prev => {
      if (prev) URL.revokeObjectURL(prev);
      return f ? URL.createObjectURL(f) : null;
    });
    setFile(f || null);
    setDetectedFaces([]);
    setRegisterFaceIndexes([]);
    setFaceNames({});
    setDetectError("");
    if (f && enrollMode === "face") detectFacesInFile(f);
  };

  const resetEnrollment = () => {
    setName("");
    setPersonId("");
    setFile(null);
    setPreviewUrl(prev => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
    setDetectedFaces([]);
    setRegisterFaceIndexes([]);
    setFaceNames({});
    setDetectError("");
  };

  const postEnrollment = async (url, data, fallbackError) => {
    let response = await fetch(url, { method: "POST", body: data });
    let result = await response.json();
    if (response.status === 409 && result.detail?.duplicate_person_id) {
      const addToExisting = window.confirm(
        `"${result.detail.duplicate_name}" is already registered. Add this face to that person instead?`
      );
      if (!addToExisting) return null;
      data.set("merge_existing", "true");
      response = await fetch(url, { method: "POST", body: data });
      result = await response.json();
    }
    if (!response.ok) throw new Error(errorDetail(result, fallbackError));
    return result;
  };

  const handleSearchFileChange = (e) => {
    const f = e.target.files?.[0];
    setSearchPreview(prev => {
      if (prev) URL.revokeObjectURL(prev);
      return f ? URL.createObjectURL(f) : null;
    });
    setSearchFile(f || null);
    if (f) {
      setSearchResults(null);
      setSearchError("");
    }
  };

  const enroll = async (e) => {
    e.preventDefault();
    const isBody = enrollMode === "body";
    if (!file) {
      setMessage(isBody
        ? "Please select a full-body, side, or back-view photo to enroll."
        : "Please select a clear face photo to enroll.");
      return;
    }
    setBusy(true);
    setMessage("");
    setError("");

    try {
      if (isBody) {
        const data = new FormData();
        data.append("image", file);
        data.append("name", name);
        data.append("person_id", personId);
        const result = await postEnrollment(
          "/api/v1/persons/enroll-appearance", data,
          "Unable to register body appearance");
        if (!result) return;
        setMessage(`✓ Body appearance profile saved for ${result.name}. Side/back views will now match as “appearance”.`);
        resetEnrollment();
        await refresh();
        return;
      }

      if (detectedFaces.length && registerFaceIndexes.length) {
        if (personId && registerFaceIndexes.length > 1) {
          throw new Error("When adding to an existing person, select only one face.");
        }
        const askPerFace = registerFaceIndexes.length > 1;
        const targets = registerFaceIndexes.map((index) => ({
          index,
          name: (askPerFace ? (faceNames[index] || "") : name).trim(),
        }));
        if (targets.some((target) => !target.name)) {
          throw new Error("Enter a name for every selected face.");
        }
        const saved = [];
        const skipped = [];
        for (const target of targets) {
          const data = new FormData();
          data.append("image", file);
          data.append("name", target.name);
          data.append("person_id", personId);
          data.append("face_index", String(target.index));
          const result = await postEnrollment(
            "/api/v1/persons/enroll", data, "Unable to register face");
          if (!result) {
            skipped.push(target.name);
            continue;
          }
          saved.push(result.name);
        }
        if (!saved.length) {
          throw new Error("No faces were registered. Adjust the selection and try again.");
        }
        setMessage(
          `✓ Registered ${saved.length} ${saved.length === 1 ? "face" : "people"}: ${saved.join(", ")}.` +
          (skipped.length ? ` Skipped: ${skipped.join(", ")}.` : "")
        );
        resetEnrollment();
        await refresh();
        return;
      }

      if (!name.trim()) {
        throw new Error("Enter a name for the new person.");
      }
      const data = new FormData();
      data.append("image", file);
      data.append("name", name);
      data.append("person_id", personId);
      const result = await postEnrollment(
        "/api/v1/persons/enroll", data, "Unable to register face");
      if (!result) return;
      setMessage(`✓ Face reference successfully saved for ${result.name}`);
      resetEnrollment();
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleReverseSearch = async (e) => {
    e.preventDefault();
    if (!searchFile) {
      setSearchError("Please select a face photo to search.");
      return;
    }
    setSearching(true);
    setSearchError("");
    setSearchResults(null);

    const data = new FormData();
    data.append("image", searchFile);
    data.append("threshold", searchThreshold);

    try {
      const res = await fetch("/api/v1/persons/search", {
        method: "POST",
        body: data,
      });
      const result = await res.json();
      if (!res.ok) {
        throw new Error(result.detail || "Search request failed");
      }
      setSearchResults(result);
    } catch (err) {
      setSearchError(err.message);
    } finally {
      setSearching(false);
    }
  };

  const remove = async (p) => {
    if (!window.confirm(`Delete ${p.name} and all saved face references and photo crops from Pi?`)) return;
    try {
      const response = await fetch(`/api/v1/persons/${p.id}`, { method: "DELETE" });
      if (response.ok) {
        setMessage(`Deleted ${p.name}`);
        setManagePerson((current) => (current?.id === p.id ? null : current));
        await refresh();
      } else {
        setError("Unable to delete person");
      }
    } catch (err) {
      setError(err.message);
    }
  };

  const openManager = (person) => {
    setManagePerson(person);
    setEditName(person.name);
    setMergeTargetId("");
    setMessage("");
    setError("");
  };

  const reloadManager = async (personId) => {
    const list = await refresh();
    if (list && personId) {
      setManagePerson(list.find((person) => person.id === personId) || null);
    }
    return list;
  };

  const savePersonName = async () => {
    if (!managePerson) return;
    const trimmed = editName.trim();
    if (!trimmed) {
      setError("Enter a name.");
      return;
    }
    setManagerBusy(true);
    setError("");
    try {
      const res = await fetch(`/api/v1/persons/${managePerson.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: trimmed }),
      });
      let data = await res.json();
      if (res.status === 409 && data.detail?.duplicate_person_id) {
        const duplicateId = data.detail.duplicate_person_id;
        if (window.confirm(
          `"${data.detail.duplicate_name}" already exists. Merge this profile into it now?`
        )) {
          const mergeRes = await fetch(`/api/v1/persons/${duplicateId}/merge`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_ids: [managePerson.id] }),
          });
          const mergeData = await mergeRes.json();
          if (!mergeRes.ok) throw new Error(errorDetail(mergeData, "Unable to merge profiles"));
          setMessage(`Merged into ${mergeData.name}. ${mergeData.references} face references are now on one profile.`);
          setManagePerson(null);
          await refresh();
          return;
        }
        throw new Error(errorDetail(data, "That name is already in use"));
      }
      if (!res.ok) throw new Error(errorDetail(data, "Unable to rename person"));
      setMessage(`Renamed to ${data.name}. Past events were relabelled.`);
      await reloadManager(managePerson.id);
      setEditName(data.name);
    } catch (err) {
      setError(err.message);
    } finally {
      setManagerBusy(false);
    }
  };

  const mergePerson = async () => {
    if (!managePerson || !mergeTargetId) return;
    const source = people.find((person) => person.id === mergeTargetId);
    if (!window.confirm(
      `Merge ${source?.name || "the selected profile"} into ${managePerson.name}? ` +
      "All faces and events move here; you can delete bad references afterwards."
    )) return;
    setManagerBusy(true);
    setError("");
    try {
      const res = await fetch(`/api/v1/persons/${managePerson.id}/merge`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source_ids: [mergeTargetId] }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(errorDetail(data, "Unable to merge profiles"));
      setMessage(`Merged ${data.merged} profile into ${data.name}: ${data.references} face references.`);
      setMergeTargetId("");
      await reloadManager(managePerson.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setManagerBusy(false);
    }
  };

  const deleteReference = async (person, reference) => {
    if (!window.confirm("Delete this face reference? It will no longer be used for matching.")) return;
    setManagerBusy(true);
    setError("");
    try {
      const res = await fetch(
        `/api/v1/persons/${person.id}/references/${reference.id}`, { method: "DELETE" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(errorDetail(data, "Unable to delete reference"));
      setMessage("Face reference deleted.");
      await reloadManager(person.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setManagerBusy(false);
    }
  };

  const deleteBodyReference = async (person, reference) => {
    if (!window.confirm("Delete this body/side profile? It will no longer be used for matching.")) return;
    setManagerBusy(true);
    setError("");
    try {
      const res = await fetch(
        `/api/v1/persons/${person.id}/appearance-references/${reference.id}`,
        { method: "DELETE" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(errorDetail(data, "Unable to delete body reference"));
      setMessage("Body reference deleted.");
      await reloadManager(person.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setManagerBusy(false);
    }
  };

  const deleteAllBodyReferences = async (person) => {
    if (!window.confirm(`Clear all clothing and body appearance profiles for ${person.name}? Biometric face recognition vectors will remain completely intact.`)) return;
    setManagerBusy(true);
    setError("");
    try {
      const res = await fetch(`/api/v1/persons/${person.id}/appearance-references`, { method: "DELETE" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(errorDetail(data, "Unable to clear clothing vectors"));
      setMessage(`Cleared ${data.count || 0} clothing vectors for ${person.name}.`);
      await reloadManager(person.id);
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setManagerBusy(false);
    }
  };

  const purgeAllStaleClothingProfiles = async () => {
    if (!window.confirm("Purge all temporary clothing/body appearance profiles across the system? This prevents outdated clothes from matching strangers while keeping all enrolled biometric faces safe.")) return;
    setBusy(true);
    setError("");
    try {
      const res = await fetch("/api/v1/persons/appearance-references/purge-stale", { method: "POST" });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(errorDetail(data, "Unable to purge stale clothing vectors"));
      setMessage(`Successfully purged ${data.count || 0} stale clothing vectors across all profiles.`);
      await refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const filteredPeople = people.filter((p) =>
    (p.name || "").toLowerCase().includes(search.toLowerCase())
  );

  const loadUnknownClusters = async () => {
    setUnknownLoading(true);
    setUnknownError("");
    try {
      const params = new URLSearchParams({
        threshold: String(clusterThreshold),
        min_sightings: String(minSightings),
        days: String(clusterDays),
        limit: "100",
      });
      const res = await fetch(`/api/v1/persons/unknown-clusters?${params}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Unable to load unknown visitors");
      setUnknownClusters(Array.isArray(data.clusters) ? data.clusters : []);
    } catch (err) {
      setUnknownError(err.message);
      setUnknownClusters([]);
    } finally {
      setUnknownLoading(false);
    }
  };

  useEffect(() => {
    if (activeTab === "unknown") loadUnknownClusters();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeTab]);

  useEffect(() => {
    if (!lightbox) return undefined;
    const onKey = (event) => {
      if (event.key === "Escape") {
        setLightbox(null);
      } else if (event.key === "ArrowRight" && lightbox.images.length > 1) {
        setLightboxZoom(1);
        setLightbox((prev) => (prev ? { ...prev, index: (prev.index + 1) % prev.images.length } : prev));
      } else if (event.key === "ArrowLeft" && lightbox.images.length > 1) {
        setLightboxZoom(1);
        setLightbox((prev) => (prev ? { ...prev, index: (prev.index - 1 + prev.images.length) % prev.images.length } : prev));
      } else if (event.key === "+" || event.key === "=") {
        setLightboxZoom((prev) => Math.min(5, Math.round((prev + 0.5) * 10) / 10));
      } else if (event.key === "-" || event.key === "_") {
        setLightboxZoom((prev) => Math.max(1, Math.round((prev - 0.5) * 10) / 10));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightbox]);

  const toggleMute = async (person) => {
    try {
      const res = await fetch(`/api/v1/persons/${person.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ suppress_alerts: !person.suppress_alerts }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Unable to update alert setting");
      setMessage(data.suppress_alerts
        ? `Alerts muted for ${person.name}. Events are still recorded.`
        : `Alerts enabled for ${person.name}.`);
      await refresh();
    } catch (err) {
      setError(err.message);
    }
  };

  const nameCluster = async (e) => {
    e.preventDefault();
    if (!namingCluster) return;
    const trimmed = clusterName.trim();
    if (!trimmed && !selectedExistingPersonId) return;
    if (!selectedFaces.length) {
      setError("Select at least one matching face to name this visitor.");
      return;
    }
    const targetId = selectedExistingPersonId || (
      selectedFaces.includes(namingCluster.representative_id)
        ? namingCluster.representative_id
        : selectedFaces[0]
    );
    const sourcePersonId = namingCluster.representative_id;
    setClusterBusy(true);
    setError("");
    const matchedPerson = people.find(p => p.id === selectedExistingPersonId);
    const effectiveName = matchedPerson?.name || trimmed;
    const payload = {
      person_id: targetId,
      target_person_id: selectedExistingPersonId || null,
      subject_ids: selectedFaces,
      name: effectiveName,
      suppress_alerts: selectedExistingPersonId ? false : !!namingCluster.muteAfterName,
      merge_into_existing: Boolean(selectedExistingPersonId),
    };
    try {
      let res = await fetch("/api/v1/persons/unknown-clusters/name", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      let data = await res.json();
      if (res.status === 409 && data.detail?.duplicate_person_id) {
        if (!window.confirm(
          `"${data.detail.duplicate_name}" already exists. Merge these selected faces into that profile?`
        )) {
          throw new Error("Choose a different name, or deselect faces that are not this person.");
        }
        res = await fetch("/api/v1/persons/unknown-clusters/name", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...payload, merge_into_existing: true }),
        });
        data = await res.json();
      }
      if (!res.ok) throw new Error(errorDetail(data, "Unable to name this visitor"));
      const summary = `Added ${data.merged} sighting${data.merged === 1 ? "" : "s"} to profile "${effectiveName}". ` +
        (data.skipped
          ? `${data.skipped} selected face${data.skipped === 1 ? " does" : "s do"} not match this person and stayed in review.`
          : "Unselected faces stay in review.");
      setMessage(summary);
      setScanMessage(summary);
      setNamingCluster(null);
      setClusterName("");
      setSelectedExistingPersonId("");
      setSelectedFaces([]);
      applySearchRename([sourcePersonId, data.id], data.name || effectiveName);
      await Promise.all([loadUnknownClusters(), refresh()]);
    } catch (err) {
      setError(err.message);
    } finally {
      setClusterBusy(false);
    }
  };

  const setClusterIgnored = async (cluster, ignored) => {
    const action = ignored ? "ignore" : "restore";
    if (ignored && !window.confirm(
      `Ignore ${cluster.member_count} sightings of this visitor? Their future alerts and notifications will be muted.`
    )) return;
    setClusterBusy(true);
    setError("");
    try {
      const res = await fetch(`/api/v1/persons/unknown-clusters/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject_ids: cluster.subject_ids }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `Unable to ${action} this visitor`);
      const summary = ignored
        ? `Ignored ${data.updated} sightings. Alerts are muted; events remain searchable.`
        : `Restored ${data.updated} sightings. Alerts are active again.`;
      setMessage(summary);
      setScanMessage(summary);
      await loadUnknownClusters();
    } catch (err) {
      setError(err.message);
    } finally {
      setClusterBusy(false);
    }
  };

  const deleteUnknownCluster = async (cluster) => {
    if (!cluster?.subject_ids?.length) return;
    const count = cluster.subject_ids.length;
    if (!window.confirm(`Permanently delete this unknown visitor group (${count} sighting${count === 1 ? "" : "s"})? This removes the anonymous profile and face vectors from Pi.`)) {
      return;
    }
    setClusterBusy(true);
    setError("");
    try {
      const res = await fetch("/api/v1/persons/unknown-clusters/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject_ids: cluster.subject_ids }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Unable to delete unknown visitor");
      const summary = `Deleted ${data.count || count} anonymous sighting(s).`;
      setMessage(summary);
      setScanMessage(summary);
      await loadUnknownClusters();
    } catch (err) {
      setError(err.message);
    } finally {
      setClusterBusy(false);
    }
  };

  const deletePageUnknownClusters = async () => {
    if (!unknownClusters.length) return;
    const allIds = Array.from(new Set(unknownClusters.flatMap(c => c.subject_ids || [c.representative_id])));
    if (!window.confirm(`Permanently delete all ${unknownClusters.length} unknown visitor groups (${allIds.length} total sightings) on this page? This cannot be undone.`)) {
      return;
    }
    setClusterBusy(true);
    setError("");
    try {
      const res = await fetch("/api/v1/persons/unknown-clusters/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject_ids: allIds }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Unable to delete page unknown clusters");
      const summary = `Deleted all ${data.count || allIds.length} anonymous sighting(s) on this page.`;
      setMessage(summary);
      setScanMessage(summary);
      await loadUnknownClusters();
    } catch (err) {
      setError(err.message);
    } finally {
      setClusterBusy(false);
    }
  };

  const deleteModalFace = async (personId) => {
    if (!personId) return;
    if (!window.confirm("Permanently delete this unknown face reference?")) return;
    setClusterBusy(true);
    try {
      const res = await fetch("/api/v1/persons/unknown-clusters/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ subject_ids: [personId] }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Unable to delete face");
      setSelectedFaces(prev => prev.filter(id => id !== personId));
      if (namingCluster) {
        const remainingMembers = (namingCluster.members || []).filter(m => m.person_id !== personId);
        const remainingSubjectIds = (namingCluster.subject_ids || []).filter(id => id !== personId);
        if (remainingMembers.length === 0 || remainingSubjectIds.length === 0) {
          closeClusterReview();
        } else {
          setNamingCluster({
            ...namingCluster,
            members: remainingMembers,
            subject_ids: remainingSubjectIds,
            member_count: remainingMembers.length,
          });
        }
      }
      loadUnknownClusters();
    } catch (err) {
      setError(err.message);
    } finally {
      setClusterBusy(false);
    }
  };

  const clusterMemberList = (cluster) => {
    if (Array.isArray(cluster.members) && cluster.members.length) return cluster.members;
    return [{
      person_id: cluster.representative_id,
      photo_url: cluster.photo_url,
      camera_ids: cluster.camera_ids || [],
      last_seen: cluster.last_seen,
      event_count: cluster.event_count || 0,
      body_profile_count: cluster.body_profile_count || 0,
      latest_snapshot_url: cluster.latest_snapshot_url || null,
    }];
  };

  const clusterFaceImages = (cluster) => clusterMemberList(cluster).map((member) => ({
    src: getMediaUrl(member.photo_url),
    label: [
      (member.camera_ids || []).join(", ") || "Unknown camera",
      member.last_seen ? new Date(member.last_seen * 1000).toLocaleString() : "",
    ].filter(Boolean).join(" · "),
    eventSrc: getMediaUrl(member.latest_snapshot_url) || null,
  }));

  const openClusterReview = (cluster) => {
    setNamingCluster(cluster);
    setClusterName("");
    // Initialize selectedFaces with all member subject IDs so that naming
    // the cluster enrolls all cluster members, not just the representative.
    setSelectedFaces(cluster.subject_ids || [cluster.representative_id]);
    setError("");
    setMessage("");
  };

  const applySearchRename = (personIds, newName) => {
    const ids = new Set(personIds.filter(Boolean));
    if (!ids.size) return;
    setSearchResults((prev) => {
      if (!prev) return prev;
      const rename = (item) => {
        const pid = item.person_id ?? item.subject_id;
        if (!ids.has(pid)) return item;
        return {
          ...item,
          person_name: newName,
          name: newName,
          display_name: newName,
          is_unknown: false,
        };
      };
      const matches = (prev.matches || []).map(rename);
      const timeline = (prev.timeline || []).map(rename);
      const bestMatch = matches.length
        ? matches[0]
        : (prev.best_match ? rename(prev.best_match) : null);
      return {
        ...prev,
        best_match: bestMatch,
        matches,
        timeline,
        similarity: bestMatch?.similarity ?? prev.similarity,
        known_matches: matches.filter((item) => !item.is_unknown).length,
        unknown_matches: matches.filter((item) => item.is_unknown).length,
      };
    });
  };

  const openSearchMatchReview = (match) => {
    if (!match?.person_id) return;
    const cameraIds = match.camera_id ? [match.camera_id] : [];
    setNamingCluster({
      representative_id: match.person_id,
      member_count: 1,
      members: [{
        person_id: match.person_id,
        photo_url: match.photo_url,
        camera_ids: cameraIds,
        last_seen: match.last_seen,
        event_count: match.event_count || 0,
        body_profile_count: 0,
        representative: true,
      }],
      members_truncated: false,
      camera_ids: cameraIds,
      last_seen: match.last_seen,
      event_count: match.event_count || 0,
      photo_url: match.photo_url,
      muteAfterName: false,
    });
    setClusterName("");
    setSelectedFaces([match.person_id]);
    setError("");
    setMessage("");
  };

  const toggleRegisterFace = (index) => {
    if (personId) {
      setRegisterFaceIndexes([index]);
      return;
    }
    setRegisterFaceIndexes((prev) => (prev.includes(index)
      ? prev.filter((value) => value !== index)
      : [...prev, index]));
  };

  const closeClusterReview = () => {
    if (clusterBusy) return;
    setNamingCluster(null);
    setSelectedFaces([]);
    setClusterName("");
    setSelectedExistingPersonId("");
    setError("");
  };

  const toggleFaceSelection = (personId) => {
    setSelectedFaces((prev) => (prev.includes(personId)
      ? prev.filter((id) => id !== personId)
      : [...prev, personId]));
  };

  const openLightbox = (images, index = 0) => {
    if (!images || !images.length) return;
    setLightboxZoom(1);
    setLightbox({ images, index: Math.max(0, Math.min(index, images.length - 1)) });
  };

  const scanEventImages = async () => {
    setScanBusy(true);
    setScanMessage("");
    setUnknownError("");
    try {
      const params = new URLSearchParams({
        limit: "25",
        days: String(clusterDays),
        min_age_seconds: "5",
      });
      const res = await fetch(`/api/v1/persons/scan-events?${params}`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Event image scan failed");
      const skipped = Number(data.skipped_small || 0);
      const unreadable = Number(data.no_face || 0);
      setScanMessage(
        `Scanned ${data.scanned} event image${data.scanned === 1 ? "" : "s"}: ` +
        `${data.faces} face${data.faces === 1 ? "" : "s"} read ` +
        `(${data.new_unknowns} new unknown, ${data.known} existing match` +
        `${data.known === 1 ? "" : "es"}).` +
        (unreadable ? ` ${unreadable} had no readable face.` : "") +
        (skipped ? ` ${skipped} too small/far to identify.` : "") +
        (data.remaining ? ` ${data.remaining} still queued — run again for more.` : "")
      );
      await loadUnknownClusters();
    } catch (err) {
      setUnknownError(err.message);
    } finally {
      setScanBusy(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-xl)" }}>
      {/* Page Title & Status Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: "var(--space-md)" }}>
        <div>
          <h2 style={{ margin: "0 0 6px 0", fontSize: "var(--font-2xl)", color: "var(--text-primary)" }}>
            👤 Known People & Face Intelligence
          </h2>
          <p style={{ margin: 0, color: "var(--text-muted)", fontSize: "var(--font-sm)" }}>
            Register clear face references, add side/back body profiles for camera angles without a frontal face,
            and run reverse image searches across all historical camera footage.
          </p>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
          <span className="chip chip--green" style={{ fontSize: "12px", padding: "4px 10px" }}>
            👥 {people.length} Registered Personnel
          </span>
          <span className="chip chip--blue" style={{ fontSize: "12px", padding: "4px 10px" }}>
            ⚡ SFace (512-d) + Body Appearance (408-d)
          </span>
        </div>
      </div>

      {/* Mode Navigation Tabs */}
      <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", borderBottom: "1px solid var(--border-subtle)", paddingBottom: "var(--space-sm)" }}>
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "roster" ? "btn-primary" : "btn-ghost"}`}
          onClick={() => setActiveTab("roster")}
          style={{ fontWeight: 700 }}
        >
          👥 Personnel Roster & Enrollment
        </button>
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "search" ? "btn-primary" : "btn-ghost"}`}
          onClick={() => setActiveTab("search")}
          style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}
        >
          <span>🔍</span> Reverse Face Search ("Find this Person")
        </button>
        <button
          type="button"
          className={`btn btn-sm ${activeTab === "unknown" ? "btn-primary" : "btn-ghost"}`}
          onClick={() => setActiveTab("unknown")}
          style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}
        >
          <span>🕵️</span> Unknown Face Review
        </button>
      </div>

      {/* Recognition Engine Status Alert */}
      <div
        className="lcs-notice"
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          margin: 0,
          background: "linear-gradient(90deg, rgba(16, 185, 129, 0.08) 0%, rgba(6, 182, 212, 0.08) 100%)",
          border: "1px solid rgba(16, 185, 129, 0.3)",
          borderRadius: "var(--radius-md)",
          padding: "var(--space-md) var(--space-lg)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)" }}>
          <span style={{ fontSize: "18px" }}>🛡️</span>
          <span style={{ fontSize: "var(--font-sm)", color: "var(--text-primary)" }}>
            {status?.available
              ? `Face recognition active. 512-d SFace embeddings verified across all cameras. Body appearance profiles: ${status?.body?.profiles ?? 0} (${status?.body?.provider || "HSV"}).`
              : statusError
                ? `Face engine status unavailable: ${statusError}`
                : status?.error || "Checking face recognition status..."}
          </span>
          {statusError && (
            <button className="btn btn-ghost btn-xs" onClick={loadStatus} style={{ fontWeight: 600 }}>
              Retry
            </button>
          )}
        </div>
        <Link to="/events?identity=known" className="btn btn-ghost btn-xs" style={{ color: "var(--accent-cyan)", fontWeight: 600 }}>
          View Verified Events ›
        </Link>
      </div>

      {activeTab === "roster" ? (
        /* ── TAB 1: Roster & Enrollment ────────────────────────────────── */
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1.6fr", gap: "12px", alignItems: "flex-start" }}>
          {/* Enrollment Form */}
          <div className="glass-card" style={{ padding: "10px 14px" }}>
            <h3 style={{ fontSize: "13px", fontWeight: 700, margin: "0 0 2px 0", color: "var(--text-primary)" }}>
              {personId ? "Add Face Angle to Existing Person" : "Enroll New Person"}
            </h3>
            <p style={{ fontSize: "10.5px", color: "var(--text-muted)", margin: "0 0 8px 0", lineHeight: 1.4 }}>
              Upload a face crop or switch to <strong>Body / Side Profile</strong> when cameras see someone from side or back.
            </p>

            <form onSubmit={enroll} style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
              <div style={{ display: "flex", gap: 6, padding: 4, background: "rgba(0,0,0,0.2)", borderRadius: "var(--radius-sm)" }}>
                <button
                  type="button"
                  className={`btn btn-sm ${enrollMode === "face" ? "btn-primary" : "btn-ghost"}`}
                  onClick={() => {
                    setEnrollMode("face");
                    if (file && !detectedFaces.length && !detectBusy) detectFacesInFile(file);
                  }}
                  style={{ flex: 1, fontSize: "11px", padding: "4px 8px" }}
                >
                  🧑 Face Reference
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${enrollMode === "body" ? "btn-primary" : "btn-ghost"}`}
                  onClick={() => setEnrollMode("body")}
                  style={{ flex: 1, fontSize: "11px", padding: "4px 8px" }}
                  title="Register a side/back view by clothing and body appearance; no frontal face required"
                >
                  🚶 Body / Side Profile
                </button>
              </div>
              <div>
                <label style={{ display: "block", fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", marginBottom: "4px" }}>
                  Target Person
                </label>
                <select
                  className="form-select"
                  value={personId}
                  onChange={(e) => {
                    setPersonId(e.target.value);
                    if (e.target.value) setRegisterFaceIndexes((prev) => prev.slice(0, 1));
                  }}
                  style={{ width: "100%" }}
                >
                  <option value="">+ Register a New Person</option>
                  {people.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.name} ({p.reference_count || p.references?.length || 0} face · {p.body_reference_count || 0} body)
                    </option>
                  ))}
                </select>
              </div>

              {!personId && registerFaceIndexes.length < 2 && (
                <div>
                  <label style={{ display: "block", fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", marginBottom: "4px" }}>
                    Full Name
                  </label>
                  <input
                    className="form-input"
                    placeholder="e.g. Vivek Ravavarapu"
                    maxLength={100}
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    style={{ width: "100%" }}
                  />
                </div>
              )}
              {!personId && registerFaceIndexes.length > 1 && (
                <div style={{ fontSize: 11, color: "var(--accent-cyan)", background: "rgba(6, 182, 212, 0.1)", border: "1px solid rgba(6, 182, 212, 0.3)", borderRadius: "var(--radius-sm)", padding: "8px 10px" }}>
                  {registerFaceIndexes.length} faces selected — name each one below. They will be registered as separate people.
                </div>
              )}

              <div>
                <label style={{ display: "block", fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", marginBottom: "4px" }}>
                  {enrollMode === "body" ? "Full-Body / Side / Back Photo (JPG / PNG)" : "Face Photo (JPG / PNG)"}
                </label>
                <input
                  type="file"
                  accept="image/jpeg,image/png"
                  required
                  onChange={handleFileChange}
                  style={{
                    width: "100%",
                    padding: "8px",
                    background: "var(--bg-surface-raised)",
                    borderRadius: "var(--radius-sm)",
                    border: "1px solid var(--border-subtle)",
                    fontSize: "var(--font-xs)",
                    color: "var(--text-secondary)",
                  }}
                />
              </div>

              {previewUrl && (
                <div style={{ display: "flex", alignItems: "center", gap: "var(--space-md)", padding: "var(--space-sm)", background: "rgba(0,0,0,0.2)", borderRadius: "var(--radius-sm)" }}>
                  <img
                    src={previewUrl}
                    alt="Preview"
                    style={{
                      width: 56,
                      height: 56,
                      borderRadius: enrollMode === "body" ? "var(--radius-sm)" : "50%",
                      objectFit: "cover",
                      border: "2px solid var(--accent-cyan)",
                    }}
                  />
                  <div style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)" }}>
                    {enrollMode === "body"
                      ? "Body photo selected. Ready to extract the 408-d clothing/appearance profile."
                      : "Photo selected. Ready to extract 512-d embedding vector."}
                  </div>
                </div>
              )}

              {enrollMode === "face" && (detectBusy || detectedFaces.length > 0 || detectError) && (
                <div style={{ display: "flex", flexDirection: "column", gap: 8, padding: "var(--space-sm)", background: "rgba(0,0,0,0.22)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)" }}>
                  <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-secondary)" }}>
                    {detectBusy
                      ? "Detecting faces..."
                      : `${detectedFaces.length} face${detectedFaces.length === 1 ? "" : "s"} detected — tick every face you want to register`}
                  </div>
                  {detectBusy && <span className="spinner" style={{ width: 18, height: 18 }} />}
                  {detectError && (
                    <div style={{ fontSize: 11, color: "var(--accent-amber, #f59e0b)" }}>{detectError}</div>
                  )}
                  {detectedFaces.length > 0 && (
                    <div style={{ display: "flex", gap: 8, overflowX: "auto", paddingBottom: 4 }}>
                      {detectedFaces.map((face) => {
                        const isSelected = registerFaceIndexes.includes(face.index);
                        return (
                          <div
                            key={face.index}
                            style={{
                              flex: "0 0 auto",
                              width: 132,
                              display: "flex",
                              flexDirection: "column",
                              gap: 5,
                              padding: 6,
                              borderRadius: "var(--radius-sm)",
                              border: `1px solid ${isSelected ? "var(--accent-cyan)" : "var(--border-subtle)"}`,
                              background: isSelected ? "rgba(6, 182, 212, 0.1)" : "rgba(0,0,0,0.18)",
                            }}
                          >
                            <button
                              type="button"
                              onClick={() => toggleRegisterFace(face.index)}
                              title={isSelected ? "Selected — will be registered" : "Click to select this face"}
                              style={{ position: "relative", padding: 0, border: "none", background: "transparent", cursor: "pointer", borderRadius: "var(--radius-sm)", overflow: "hidden" }}
                            >
                              <img
                                src={face.preview}
                                alt={`Detected face ${face.index + 1}`}
                                style={{ width: "100%", height: 96, objectFit: "cover", display: "block" }}
                              />
                              <span style={{ position: "absolute", top: 4, left: 4, width: 16, height: 16, borderRadius: 3, background: isSelected ? "var(--accent-cyan)" : "rgba(0,0,0,0.6)", border: "1px solid rgba(255,255,255,0.6)", color: "#fff", fontSize: 11, lineHeight: "14px", textAlign: "center", fontWeight: 800 }}>
                                {isSelected ? "✓" : ""}
                              </span>
                              <span style={{ position: "absolute", right: 4, bottom: 4, background: "rgba(0,0,0,0.72)", color: "#fff", borderRadius: 4, fontSize: 9, padding: "1px 4px" }}>
                                {Math.round(face.score * 100)}% face
                              </span>
                            </button>
                            {isSelected && !personId && registerFaceIndexes.length > 1 && (
                              <input
                                className="form-input"
                                placeholder="Name this person"
                                maxLength={100}
                                value={faceNames[face.index] || ""}
                                onChange={(e) => setFaceNames((prev) => ({ ...prev, [face.index]: e.target.value }))}
                                onKeyDown={(e) => { if (e.key === "Enter") e.preventDefault(); }}
                                style={{ fontSize: 11, padding: "4px 6px", width: "100%" }}
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                  {detectedFaces.length > 1 && (
                    <div style={{ fontSize: 10, color: "var(--text-muted)", lineHeight: 1.5 }}>
                      Two faces in one frame: select both and give each a name to register them as two separate people.
                      Selecting a Target Person above limits registration to one face.
                    </div>
                  )}
                </div>
              )}

              <button
                type="submit"
                className="btn btn-primary"
                disabled={busy || (enrollMode === "face" && !status?.available)}
                style={{ marginTop: "var(--space-xs)", fontWeight: 700 }}
              >
                {busy
                  ? "Extracting & Saving..."
                  : enrollMode === "body"
                    ? "💾 Save Body Profile"
                    : "💾 Register Face"}
              </button>
              {enrollMode === "body" && (
                <div style={{ fontSize: "11px", color: "var(--text-muted)", lineHeight: 1.5 }}>
                  Body profiles match by clothing colours and silhouette only, are labelled <strong>appearance</strong> (not biometric),
                  and require {status?.body?.threshold ? Math.round(status.body.threshold * 100) : 84}% similarity on repeated frames.
                </div>
              )}

              {message && (
                <div style={{ padding: "8px 12px", background: "rgba(16, 185, 129, 0.15)", border: "1px solid rgba(16, 185, 129, 0.4)", borderRadius: "var(--radius-sm)", color: "var(--accent-green)", fontSize: "var(--font-xs)", fontWeight: 600 }}>
                  {message}
                </div>
              )}
              {error && (
                <div style={{ padding: "8px 12px", background: "rgba(239, 68, 68, 0.15)", border: "1px solid rgba(239, 68, 68, 0.4)", borderRadius: "var(--radius-sm)", color: "var(--accent-red)", fontSize: "var(--font-xs)", fontWeight: 600 }}>
                  {error}
                </div>
              )}
            </form>
          </div>

          {/* Known People Roster */}
          <div className="glass-card" style={{ padding: "10px 14px", display: "flex", flexDirection: "column", gap: "8px" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px" }}>
              <h3 style={{ fontSize: "13px", fontWeight: 700, margin: 0, color: "var(--text-primary)" }}>
                Registered Personnel Directory ({people.length})
              </h3>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-secondary btn-xs"
                  onClick={purgeAllStaleClothingProfiles}
                  disabled={busy}
                  style={{
                    fontSize: "10.5px", padding: "2px 7px", fontWeight: 600,
                    color: "var(--accent-yellow)", border: "1px solid rgba(234, 179, 8, 0.4)",
                    background: "rgba(234, 179, 8, 0.08)"
                  }}
                  title="Purge all temporary clothing/appearance profiles to stop outdated clothes from matching strangers"
                >
                  🧹 Purge Stale Clothes
                </button>
                <input
                  className="form-input"
                  placeholder="Search enrolled people..."
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  style={{ fontSize: "11px", padding: "2px 8px", width: "150px" }}
                />
              </div>
            </div>

            {filteredPeople.length === 0 ? (
              <div style={{ textAlign: "center", padding: "var(--space-xl)", color: "var(--text-muted)", fontSize: "var(--font-sm)" }}>
                {search ? "No person matches your search." : "No registered personnel yet. Use the form on the left or enroll from an event snapshot."}
              </div>
            ) : (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(200px, 1fr))", gap: "8px" }}>
                {filteredPeople.map((p) => (
                  <div
                    key={p.id}
                    style={{
                      background: "var(--bg-surface-raised)",
                      borderRadius: "var(--radius-sm)",
                      padding: "8px 10px",
                      border: "1px solid var(--border-subtle)",
                      display: "flex",
                      flexDirection: "column",
                      gap: "6px",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                      <div style={{ position: "relative", flexShrink: 0 }}>
                        <img
                          src={getMediaUrl(p.photo_url)}
                          alt={p.name}
                          style={{
                            width: 34,
                            height: 34,
                            borderRadius: "50%",
                            objectFit: "cover",
                            border: "2px solid var(--accent-green)",
                            boxShadow: "0 0 6px rgba(16, 185, 129, 0.3)",
                          }}
                          onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                        />
                        <span
                          style={{
                            position: "absolute",
                            bottom: -2,
                            right: -2,
                            background: "var(--accent-green)",
                            color: "#fff",
                            borderRadius: "50%",
                            width: 13,
                            height: 13,
                            fontSize: "9px",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "center",
                            fontWeight: 800,
                          }}
                        >
                          ✓
                        </span>
                      </div>

                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ fontSize: "12px", fontWeight: 700, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {p.name}
                        </div>
                        <div style={{ fontSize: "10.5px", color: "var(--accent-cyan)", fontWeight: 600, display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                          <span>{p.reference_count || p.references?.length || 0} face · {p.body_reference_count || 0} body</span>
                          {p.body_reference_count > 0 && (
                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              onClick={(e) => { e.stopPropagation(); deleteAllBodyReferences(p); }}
                              style={{ fontSize: "9px", padding: "0 4px", color: "var(--accent-yellow)", lineHeight: 1.2, height: "16px" }}
                              title="Clear clothing vectors for this person"
                            >
                              Clear Clothes
                            </button>
                          )}
                        </div>
                        <div style={{ fontSize: "9.5px", color: "var(--text-muted)", marginTop: "1px" }}>
                          ID: <code style={{ color: "var(--text-secondary)" }}>{p.id.slice(0, 8)}...</code>
                        </div>
                        {(p.duplicate_name_count > 1 || p.suspect_count > 0) && (
                          <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                            {p.duplicate_name_count > 1 && (
                              <span className="chip" style={{ fontSize: 9, padding: "1px 6px", background: "rgba(245,158,11,0.18)", color: "#f59e0b" }}>
                                ⚠ {p.duplicate_name_count} profiles share this name
                              </span>
                            )}
                            {p.suspect_count > 0 && (
                              <span className="chip" style={{ fontSize: 9, padding: "1px 6px", background: "rgba(239,68,68,0.16)", color: "var(--accent-red)" }}>
                                ⚠ {p.suspect_count} photo to review{p.suspect_count === 1 ? "" : "s"}
                              </span>
                            )}
                          </div>
                        )}
                      </div>
                    </div>

                    <div style={{ fontSize: "11px", color: "var(--text-muted)", background: "rgba(0,0,0,0.2)", padding: "6px 8px", borderRadius: "var(--radius-sm)" }}>
                      <div>
                        <strong>Last Seen:</strong>{" "}
                        {p.last_seen ? new Date(p.last_seen * 1000).toLocaleString() : "Never recorded"}
                      </div>
                      {p.latest_camera && (
                        <div style={{ marginTop: 2 }}>
                          <strong>Latest Location:</strong> <span style={{ color: "var(--accent-cyan)" }}>{p.latest_camera}</span>
                        </div>
                      )}
                      {p.event_count > 0 && (
                        <div style={{ marginTop: 2 }}>
                          <strong>Total Matches:</strong> {p.event_count} detections
                        </div>
                      )}
                      {p.suppress_alerts && (
                        <div style={{ marginTop: 2, color: "var(--accent-amber, #f59e0b)", fontWeight: 600 }}>
                          🔕 Alerts muted — events are still recorded
                        </div>
                      )}
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)", marginTop: "auto", paddingTop: "4px", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => openManager(p)}
                        title="Rename, merge, and review every registered face photo"
                        style={{ fontSize: "11px", padding: "3px 8px", color: "var(--text-primary)" }}
                      >
                        ⚙ Manage
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => {
                          setPersonId(p.id);
                          window.scrollTo({ top: 0, behavior: "smooth" });
                        }}
                        title="Add another face angle or a side/back body profile"
                        style={{ fontSize: "11px", padding: "3px 8px" }}
                      >
                        + Add Face / Body
                      </button>
                      <Link
                        to={`/events?search=${encodeURIComponent(p.name)}&identity=known`}
                        className="btn btn-ghost btn-xs"
                        title="View all events matching this person"
                        style={{ fontSize: "11px", padding: "3px 8px", color: "var(--accent-cyan)" }}
                      >
                        Events ›
                      </Link>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => toggleMute(p)}
                        title={p.suppress_alerts ? "Enable notifications for this person" : "Mute notifications for this person (known staff)"}
                        style={{ fontSize: "11px", padding: "3px 8px", color: p.suppress_alerts ? "var(--accent-amber, #f59e0b)" : "var(--text-muted)" }}
                      >
                        {p.suppress_alerts ? "🔕" : "🔔"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        onClick={() => remove(p)}
                        title="Delete person and all face embeddings from Pi"
                        style={{ fontSize: "11px", padding: "3px 8px", color: "var(--accent-red)", marginLeft: "auto" }}
                      >
                        🗑️
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      ) : activeTab === "search" ? (
        /* ── TAB 2: Reverse Face Search ("Find this Person") ──────────── */
        <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-xl)" }}>
          <div className="glass-card" style={{ padding: "var(--space-xl)" }}>
            <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 700, margin: "0 0 var(--space-xs) 0", color: "var(--text-primary)", display: "flex", alignItems: "center", gap: 8 }}>
              <span>🔍</span> Reverse Face Search — Find Person Across All Cameras
            </h3>
            <p style={{ fontSize: "var(--font-xs)", color: "var(--text-muted)", margin: "0 0 var(--space-lg) 0", maxWidth: 760 }}>
              Upload any face photo (portrait, smartphone photo, or crop). The system calculates its 512-dimensional SFace vector and scans <strong>both known profiles and anonymous Unknown Visitor review faces</strong>, so a person who was never named still appears here and can be named on the spot.
            </p>

            <form onSubmit={handleReverseSearch} style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr", gap: "var(--space-xl)", alignItems: "center" }}>
              <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
                <div>
                  <label style={{ display: "block", fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)", marginBottom: "6px" }}>
                    Select Face Photo to Search
                  </label>
                  <input
                    type="file"
                    accept="image/jpeg,image/png"
                    required
                    onChange={handleSearchFileChange}
                    style={{
                      width: "100%",
                      padding: "10px",
                      background: "var(--bg-surface-raised)",
                      borderRadius: "var(--radius-sm)",
                      border: "1px solid var(--border-subtle)",
                      fontSize: "var(--font-xs)",
                      color: "var(--text-secondary)",
                    }}
                  />
                </div>

                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
                    <label style={{ fontSize: "var(--font-xs)", fontWeight: 600, color: "var(--text-secondary)" }}>
                      Similarity Threshold: {Math.round(searchThreshold * 100)}%
                    </label>
                    <span style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                      (Default: 40% for varied angles)
                    </span>
                  </div>
                  <input
                    type="range"
                    min="0.30"
                    max="0.75"
                    step="0.05"
                    value={searchThreshold}
                    onChange={(e) => setSearchThreshold(parseFloat(e.target.value))}
                    style={{ width: "100%" }}
                  />
                </div>

                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={searching || !searchFile}
                  style={{ fontWeight: 700, padding: "10px", display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}
                >
                  {searching ? (
                    <>
                      <span className="spinner" style={{ width: 16, height: 16 }} />
                      Computing 512-d Vector & Scanning SQLite...
                    </>
                  ) : (
                    "🔍 Search Historical Sightings"
                  )}
                </button>
              </div>

              {/* Photo Preview Card */}
              <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", padding: "var(--space-lg)", background: "rgba(0,0,0,0.25)", borderRadius: "var(--radius-md)", border: "1px solid var(--border-subtle)", minHeight: 160 }}>
                {searchPreview ? (
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 8 }}>
                    <img
                      src={searchPreview}
                      alt="Query face"
                      style={{ width: 90, height: 90, borderRadius: "50%", objectFit: "cover", border: "3px solid var(--accent-cyan)", boxShadow: "0 0 16px rgba(6, 182, 212, 0.4)" }}
                    />
                    <span style={{ fontSize: "11px", color: "var(--accent-cyan)", fontWeight: 600 }}>Query Face Image</span>
                  </div>
                ) : (
                  <div style={{ textAlign: "center", color: "var(--text-muted)", fontSize: "var(--font-xs)" }}>
                    <span style={{ fontSize: "32px", display: "block", marginBottom: 6 }}>🖼️</span>
                    Upload a face to see instant preview & embedding verification
                  </div>
                )}
              </div>
            </form>

            {searchError && (
              <div style={{ marginTop: "var(--space-md)", padding: "10px 14px", background: "rgba(239, 68, 68, 0.15)", border: "1px solid rgba(239, 68, 68, 0.4)", borderRadius: "var(--radius-sm)", color: "var(--accent-red)", fontSize: "var(--font-xs)", fontWeight: 600 }}>
                ⚠️ {searchError}
              </div>
            )}
          </div>

          {/* Search Results Display */}
          {searchResults && (
            <div className="glass-card" style={{ padding: "var(--space-xl)", display: "flex", flexDirection: "column", gap: "var(--space-lg)", animation: "fade-in 0.3s ease both" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "var(--space-sm)" }}>
                <div>
                  <h3 style={{ fontSize: "var(--font-md)", fontWeight: 700, margin: 0, color: "var(--text-primary)" }}>
                    Search Results ({searchResults.total_timeline_events} Sightings Found)
                  </h3>
                  <div style={{ fontSize: "11px", color: "var(--text-muted)", marginTop: 2 }}>
                    Best similarity: <strong style={{ color: searchResults.best_match?.is_unknown ? "var(--accent-amber, #f59e0b)" : "var(--accent-green)" }}>{Math.round(searchResults.similarity * 100)}%</strong> against known profiles + unknown review faces
                  </div>
                </div>

                {searchResults.best_match && (() => {
                  const best = searchResults.best_match;
                  const unknown = !!best.is_unknown;
                  const accent = unknown ? "var(--accent-amber, #f59e0b)" : "var(--accent-green)";
                  const rgb = unknown ? "245, 158, 11" : "16, 185, 129";
                  return (
                    <div style={{ display: "flex", alignItems: "center", gap: 8, background: `rgba(${rgb}, 0.12)`, border: `1px solid rgba(${rgb}, 0.35)`, borderRadius: "var(--radius-md)", padding: "6px 12px" }}>
                      <img
                        src={getMediaUrl(best.photo_url)}
                        alt={best.display_name || best.name}
                        onClick={() => openLightbox([{ src: getMediaUrl(best.photo_url), label: `${best.display_name || best.name} · ${Math.round(best.similarity * 100)}% match` }])}
                        style={{ width: 40, height: 40, borderRadius: "50%", objectFit: "cover", border: `2px solid ${accent}`, cursor: "zoom-in" }}
                        onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                      />
                      <div>
                        <div style={{ fontSize: "var(--font-xs)", fontWeight: 700, color: "var(--text-primary)" }}>
                          {unknown ? "◌ Unknown visitor match: " : "✓ Identified: "}
                          {best.display_name || best.name}
                        </div>
                        <div style={{ fontSize: "10px", color: accent, fontWeight: 600 }}>
                          {Math.round(best.similarity * 100)}% Cosine Match
                        </div>
                      </div>
                      {unknown && (
                        <button
                          type="button"
                          className="btn btn-primary btn-xs"
                          style={{ marginLeft: 6, fontWeight: 700 }}
                          onClick={() => openSearchMatchReview(best)}
                        >
                          🏷 Name
                        </button>
                      )}
                    </div>
                  );
                })()}
              </div>

              {Array.isArray(searchResults.matches) && searchResults.matches.length > 0 && (
                <div>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
                    <span style={{ fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)" }}>
                      Matched Profiles ({searchResults.matches.length})
                    </span>
                    <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      {searchResults.known_matches || 0} known · <strong style={{ color: searchResults.unknown_matches ? "var(--accent-amber, #f59e0b)" : "inherit" }}>{searchResults.unknown_matches || 0} unknown review</strong>
                    </span>
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))", gap: "var(--space-sm)" }}>
                    {searchResults.matches.map((match) => {
                      const unknown = !!match.is_unknown;
                      const accent = unknown ? "var(--accent-amber, #f59e0b)" : "var(--accent-green)";
                      return (
                        <div
                          key={match.person_id}
                          style={{
                            display: "flex",
                            gap: "var(--space-sm)",
                            alignItems: "center",
                            background: "var(--bg-surface-raised)",
                            border: `1px solid ${unknown ? "rgba(245, 158, 11, 0.45)" : "var(--border-subtle)"}`,
                            borderRadius: "var(--radius-md)",
                            padding: "var(--space-sm)",
                          }}
                        >
                          <button
                            type="button"
                            onClick={() => openLightbox([{ src: getMediaUrl(match.photo_url), label: `${match.display_name || match.name} · ${Math.round(match.similarity * 100)}% match` }])}
                            title="Open full view"
                            style={{ padding: 0, border: "none", background: "transparent", cursor: "zoom-in", flexShrink: 0, borderRadius: "var(--radius-sm)", overflow: "hidden" }}
                          >
                            <img
                              src={getMediaUrl(match.photo_url)}
                              alt={match.display_name || match.name}
                              style={{ width: 80, height: 80, display: "block", objectFit: "contain", background: "#000", border: `1px solid ${accent}`, borderRadius: "var(--radius-sm)" }}
                              onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                            />
                          </button>
                          <div style={{ flex: 1, minWidth: 0 }}>
                            <div style={{ fontSize: "var(--font-xs)", fontWeight: 700, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={match.display_name || match.name}>
                              {match.display_name || match.name}
                            </div>
                            <div style={{ fontSize: 10, color: accent, fontWeight: 600, marginTop: 1 }}>
                              {unknown ? "◌ Unknown review face" : "✓ Known profile"} · {Math.round(match.similarity * 100)}%
                            </div>
                            <div style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 2 }}>
                              {match.event_count || 0} events{match.last_seen ? ` · ${new Date(match.last_seen * 1000).toLocaleDateString()}` : ""}
                            </div>
                            {unknown && (
                              <button
                                type="button"
                                className="btn btn-primary btn-xs"
                                style={{ marginTop: 5, fontWeight: 700, fontSize: 10, padding: "2px 8px" }}
                                onClick={() => openSearchMatchReview(match)}
                              >
                                🏷 Name this visitor
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  {searchResults.unknown_matches > 0 && (
                    <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 8, lineHeight: 1.6 }}>
                      Unknown matches are anonymous review faces captured by the cameras. Naming one adds that face to Known People,
                      relabels its past sightings, and applies normal known-person alert rules going forward.
                    </div>
                  )}
                </div>
              )}

              {searchResults.timeline.length === 0 ? (
                <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--text-muted)", fontSize: "var(--font-sm)" }}>
                  No historical event sightings found matching this face with threshold ≥ {Math.round(searchThreshold * 100)}%. Try lowering the similarity threshold.
                </div>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: "var(--space-md)" }}>
                  {searchResults.timeline.map((item) => (
                    <div
                      key={item.event_id}
                      onClick={() => setSelectedViewerEventId(item.event_id)}
                      style={{
                        background: "var(--bg-surface-raised)",
                        border: "1px solid var(--border-subtle)",
                        borderRadius: "var(--radius-md)",
                        padding: "var(--space-md)",
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        gap: "var(--space-md)",
                        transition: "all var(--transition-fast)",
                      }}
                      onMouseEnter={(e) => {
                        e.currentTarget.style.borderColor = "var(--accent-cyan)";
                        e.currentTarget.style.background = "var(--bg-surface-hover)";
                      }}
                      onMouseLeave={(e) => {
                        e.currentTarget.style.borderColor = "var(--border-subtle)";
                        e.currentTarget.style.background = "var(--bg-surface-raised)";
                      }}
                      title="Click to view full snapshot and AI breakdown"
                    >
                      <img
                        src={getSnapshotUrl(item.snapshot_path)}
                        alt="Sighting"
                        style={{ width: 60, height: 60, borderRadius: "var(--radius-sm)", objectFit: "cover", border: "1px solid var(--border-subtle)", flexShrink: 0 }}
                        onError={(e) => { e.currentTarget.style.display = "none"; }}
                      />
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 4 }}>
                          <span style={{ fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                            {item.display_name || item.person_name || item.class_name}
                          </span>
                          <span
                            className="chip"
                            style={item.is_unknown
                              ? { fontSize: "10px", padding: "1px 5px", flexShrink: 0, background: "rgba(245,158,11,0.18)", color: "#f59e0b" }
                              : { fontSize: "10px", padding: "1px 5px", flexShrink: 0, background: "rgba(16,185,129,0.18)", color: "var(--accent-green)" }}
                          >
                            {Math.round(item.similarity * 100)}% match
                          </span>
                        </div>
                        <div style={{ fontSize: "11px", color: "var(--accent-cyan)", marginTop: 2 }}>
                          📍 {item.camera_id}
                        </div>
                        <div style={{ fontSize: "10px", color: "var(--text-muted)", marginTop: 2 }}>
                          🕒 {new Date(item.start_time * 1000).toLocaleString()}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Event Details Viewer Modal */}
          {selectedViewerEventId && searchResults && (
            <EventViewer
              events={searchResults.timeline}
              selectedId={selectedViewerEventId}
              onSelect={setSelectedViewerEventId}
              onClose={() => setSelectedViewerEventId(null)}
              page={1}
              totalPages={1}
              totalItems={searchResults.timeline.length}
            />
          )}
        </div>
      ) : (
        /* ── TAB 3: Unknown Visitor Review ────────────────────────────── */
        <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-xl)" }}>
          <div className="glass-card" style={{ padding: "var(--space-xl)" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "var(--space-lg)", flexWrap: "wrap", marginBottom: "var(--space-lg)" }}>
              <div style={{ maxWidth: 720 }}>
                <h3 style={{ fontSize: "var(--font-lg)", fontWeight: 700, margin: "0 0 4px 0", color: "var(--text-primary)" }}>
                  🕵️ Unknown Visitor Review
                </h3>
                <p style={{ margin: 0, fontSize: "var(--font-xs)", color: "var(--text-muted)", lineHeight: 1.6 }}>
                  Every readable face from a live track or a saved event image stays here until you name it
                  (up to 30 days). Open a group to see all matched faces side by side, click any face for a
                  full view, then select only the sightings that belong to the same person before naming.
                  Single sightings are included; raise the minimum to focus on recurring visitors. Body
                  profiles from side/back views are merged with the selected faces.
                </p>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: "var(--space-xs)", flexWrap: "wrap" }}>
                <select
                  className="form-select"
                  value={clusterDays}
                  onChange={(e) => setClusterDays(parseInt(e.target.value, 10))}
                  disabled={unknownLoading || scanBusy}
                  title="Review window"
                  style={{ width: 118, fontSize: 11 }}
                >
                  <option value={7}>Last 7 days</option>
                  <option value={30}>Last 30 days</option>
                </select>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={scanEventImages}
                  disabled={scanBusy || unknownLoading}
                  title="Read faces from saved person-event snapshots"
                >
                  {scanBusy ? "Scanning event images..." : "📷 Scan Event Images"}
                </button>
                <button type="button" className="btn btn-primary btn-sm" onClick={loadUnknownClusters} disabled={unknownLoading || scanBusy}>
                  {unknownLoading ? "Clustering..." : "↻ Refresh Clusters"}
                </button>
                {unknownClusters.length > 0 && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={deletePageUnknownClusters}
                    disabled={clusterBusy || unknownLoading}
                    style={{ color: "var(--accent-red)", borderColor: "rgba(239, 68, 68, 0.4)" }}
                    title="Delete all unknown visitor groups shown on this page"
                  >
                    🗑 Delete Page ({unknownClusters.length})
                  </button>
                )}
              </div>
            </div>

            {scanMessage && (
              <div style={{ padding: "10px 14px", background: "rgba(34, 197, 94, 0.12)", border: "1px solid rgba(34, 197, 94, 0.35)", borderRadius: "var(--radius-sm)", color: "var(--accent-green)", fontSize: "var(--font-xs)", fontWeight: 600, marginBottom: "var(--space-md)" }}>
                {scanMessage}
              </div>
            )}

            <div style={{ display: "grid", gridTemplateColumns: "1.5fr 1fr", gap: "var(--space-xl)", marginBottom: "var(--space-lg)" }}>
              <div>
                <label className="form-label" style={{ display: "flex", justifyContent: "space-between" }}>
                  <span>Face similarity threshold</span>
                  <strong style={{ color: "var(--accent-cyan)" }}>{Math.round(clusterThreshold * 100)}% (default: 38%)</strong>
                </label>
                <input
                  type="range" className="form-range" min="0.15" max="0.65" step="0.01"
                  value={clusterThreshold}
                  onChange={(e) => setClusterThreshold(parseFloat(e.target.value))}
                />
                <div style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 2 }}>
                  Lower groups more faces together; higher keeps only very similar faces in one group.
                </div>
              </div>
              <div>
                <label className="form-label">Minimum sightings per group</label>
                <select className="form-select" value={minSightings} onChange={(e) => setMinSightings(parseInt(e.target.value))}>
                  <option value={1}>1 — show everyone</option>
                  <option value={2}>2 — recurring visitors</option>
                  <option value={3}>3+ — frequent visitors</option>
                  <option value={5}>5+ — very frequent</option>
                </select>
              </div>
            </div>

            {unknownError && (
              <div style={{ padding: "10px 14px", background: "rgba(239, 68, 68, 0.15)", border: "1px solid rgba(239, 68, 68, 0.4)", borderRadius: "var(--radius-sm)", color: "var(--accent-red)", fontSize: "var(--font-xs)", fontWeight: 600, marginBottom: "var(--space-md)" }}>
                ⚠️ {unknownError}
              </div>
            )}

            {unknownLoading ? (
              <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--text-muted)" }}>
                <span className="spinner" /> Clustering anonymous face vectors on the edge device...
              </div>
            ) : unknownClusters.length === 0 ? (
              <div style={{ textAlign: "center", padding: "var(--space-2xl)", color: "var(--text-muted)", fontSize: "var(--font-sm)" }}>
                No unknown visitors found in the last {clusterDays} days with these settings.
                Use “Scan Event Images” to read faces from saved snapshots, lower the threshold,
                or set minimum sightings to 1 to see more.
              </div>
            ) : (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(280px, 1fr))", gap: "var(--space-md)" }}>
                {unknownClusters.map((cluster) => (
                  <div
                    key={cluster.representative_id}
                    style={{
                      background: "var(--bg-surface-raised)",
                      border: `1px solid ${cluster.ignored ? "rgba(245, 158, 11, 0.4)" : "var(--border-subtle)"}`,
                      borderRadius: "var(--radius-md)",
                      padding: "var(--space-md)",
                      display: "flex",
                      flexDirection: "column",
                      gap: "var(--space-sm)",
                    }}
                  >
                    <div style={{ display: "flex", gap: "var(--space-md)", alignItems: "center" }}>
                      <button
                        type="button"
                        onClick={() => openLightbox(clusterFaceImages(cluster))}
                        title="Open full view of all matched faces"
                        style={{ position: "relative", padding: 0, border: "none", background: "transparent", cursor: "zoom-in", flexShrink: 0, borderRadius: "var(--radius-sm)", overflow: "hidden" }}
                      >
                        <img
                          src={getMediaUrl(cluster.photo_url)}
                          alt="Unknown visitor"
                          style={{ width: 112, height: 112, display: "block", objectFit: "contain", background: "#000", border: "2px solid var(--border-subtle)", borderRadius: "var(--radius-sm)" }}
                          onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                        />
                        <span style={{ position: "absolute", right: 4, bottom: 4, background: "rgba(0,0,0,0.7)", color: "#fff", borderRadius: 4, fontSize: 10, padding: "1px 5px" }}>
                          ⤢ Full view
                        </span>
                      </button>
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                          <span className="chip chip--blue" style={{ fontSize: 10, padding: "2px 7px" }}>
                            {cluster.member_count} sighting{cluster.member_count === 1 ? "" : "s"}
                          </span>
                          {cluster.ignored && (
                            <span className="chip" style={{ fontSize: 10, padding: "2px 7px", background: "rgba(245,158,11,0.18)", color: "#f59e0b" }}>
                              Ignored
                            </span>
                          )}
                          {cluster.body_profile_count > 0 && (
                            <span className="chip chip--green" style={{ fontSize: 10, padding: "2px 7px" }}>
                              👕 {cluster.body_profile_count} body
                            </span>
                          )}
                        </div>
                        <div style={{ fontSize: 11, color: "var(--accent-cyan)", marginTop: 4, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          📍 {cluster.camera_ids.join(", ") || "Unknown camera"}
                        </div>
                        <div style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 2 }}>
                          🕒 Last seen {new Date(cluster.last_seen * 1000).toLocaleString()}
                        </div>
                      </div>
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-muted)", background: "rgba(0,0,0,0.2)", padding: "6px 8px", borderRadius: "var(--radius-sm)", display: "flex", justifyContent: "space-between", gap: 8 }}>
                      <span><strong>{cluster.event_count}</strong> events</span>
                      <span>first {new Date(cluster.first_seen * 1000).toLocaleDateString()}</span>
                      <span>{Math.round(cluster.confidence * 100)}% group</span>
                    </div>
                    <div style={{ display: "flex", gap: "var(--space-xs)", marginTop: "auto", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="btn btn-primary btn-xs"
                        disabled={clusterBusy}
                        onClick={() => openClusterReview(cluster)}
                        style={{ flex: 1, minWidth: 130, fontWeight: 700 }}
                      >
                        🔍 Review & Name
                      </button>
                      {cluster.latest_snapshot_url && (
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          onClick={() => openLightbox([{ src: cluster.latest_snapshot_url, label: "Latest event snapshot" }])}
                          title="Open the latest event image"
                        >
                          🖼 Event
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        disabled={clusterBusy}
                        onClick={() => setClusterIgnored(cluster, !cluster.ignored)}
                        style={{ color: cluster.ignored ? "var(--accent-green)" : "var(--accent-amber, #f59e0b)" }}
                      >
                        {cluster.ignored ? "↩ Restore" : "🔕 Ignore"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        disabled={clusterBusy}
                        onClick={() => deleteUnknownCluster(cluster)}
                        style={{ color: "var(--accent-red)" }}
                        title="Delete this unknown visitor group and associated face vectors"
                      >
                        🗑 Delete
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {namingCluster && (() => {
            const members = clusterMemberList(namingCluster);
            const images = clusterFaceImages(namingCluster);
            return (
              <div
                role="presentation"
                onClick={closeClusterReview}
                style={{ position: "fixed", inset: 0, zIndex: 1000, background: "rgba(0,0,0,0.7)", display: "flex", alignItems: "center", justifyContent: "center", padding: "var(--space-md)" }}
              >
                <form
                  onSubmit={nameCluster}
                  onClick={(e) => e.stopPropagation()}
                  className="glass-card"
                  style={{ width: "100%", maxWidth: 1120, maxHeight: "92vh", overflowY: "auto", padding: "var(--space-xl)", display: "flex", flexDirection: "column", gap: "var(--space-md)" }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "var(--space-md)" }}>
                    <div>
                      <h3 style={{ margin: 0, fontSize: "var(--font-lg)", fontWeight: 700, color: "var(--text-primary)" }}>
                        {members.length === 1 ? "Name Visitor" : "Review & Name Visitor"}
                      </h3>
                      <p style={{ margin: "4px 0 0 0", fontSize: "var(--font-xs)", color: "var(--text-muted)", lineHeight: 1.6 }}>
                        {members.length === 1
                          ? "This face was matched by reverse image search. Check the preview, enter a name, and it becomes a known person: past sightings are relabelled and future alerts follow known-person rules. Click the face for the full image."
                          : `These ${members.length} face profiles were grouped by similarity. Only the group reference (★) is selected by default — compare every face and tick the ones that are truly the same person. Only selected faces (and their body profiles) are merged and renamed; everyone else stays in review. Click a face for the full image.`}
                      </p>
                    </div>
                    <button type="button" className="btn btn-ghost btn-xs" onClick={closeClusterReview} disabled={clusterBusy} aria-label="Close">
                      ✕
                    </button>
                  </div>

                  <div style={{ display: "flex", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={() => setSelectedFaces(members.map((member) => member.person_id))}
                      disabled={clusterBusy || selectedFaces.length === members.length}
                    >
                      Select all
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-xs"
                      onClick={() => setSelectedFaces([])}
                      disabled={clusterBusy || selectedFaces.length === 0}
                    >
                      Clear
                    </button>
                    <span className="chip chip--blue" style={{ fontSize: 11 }}>
                      {selectedFaces.length} of {members.length} selected
                    </span>
                    {members.length > 1 && selectedFaces.length > 0 && selectedFaces.length < members.length && (
                      <button
                        type="button"
                        className="btn btn-ghost btn-xs"
                        style={{ color: "var(--accent-red)", marginLeft: "auto" }}
                        disabled={clusterBusy}
                        onClick={async () => {
                          const unselectedIds = members.filter(m => !selectedFaces.includes(m.person_id)).map(m => m.person_id);
                          if (!window.confirm(`Delete the ${unselectedIds.length} unselected face(s)? They will be permanently removed.`)) return;
                          setClusterBusy(true);
                          try {
                            await fetch("/api/v1/persons/unknown-clusters/delete", {
                              method: "POST",
                              headers: { "Content-Type": "application/json" },
                              body: JSON.stringify({ subject_ids: unselectedIds }),
                            });
                            const remaining = members.filter(m => selectedFaces.includes(m.person_id));
                            setNamingCluster({ ...namingCluster, members: remaining, subject_ids: remaining.map(m => m.person_id), member_count: remaining.length });
                            loadUnknownClusters();
                          } catch (err) {
                            setError(err.message);
                          } finally {
                            setClusterBusy(false);
                          }
                        }}
                      >
                        🗑 Delete unselected ({members.length - selectedFaces.length})
                      </button>
                    )}
                    {selectedFaces.length === 0 && (
                      <span style={{ fontSize: 11, color: "var(--accent-amber, #f59e0b)" }}>
                        Select at least one face to enable saving.
                      </span>
                    )}
                  </div>

                  <div
                    style={{
                      display: "flex",
                      gap: "var(--space-sm)",
                      overflowX: "auto",
                      paddingBottom: "var(--space-sm)",
                      alignItems: "stretch",
                    }}
                  >
                    {members.map((member, index) => {
                      const isSelected = selectedFaces.includes(member.person_id);
                      const image = images[index];
                      return (
                        <div
                          key={member.person_id}
                          style={{
                            flex: "0 0 auto",
                            width: 200,
                            display: "flex",
                            flexDirection: "column",
                            gap: 6,
                            background: isSelected ? "rgba(6, 182, 212, 0.12)" : "rgba(0,0,0,0.22)",
                            border: `1px solid ${isSelected ? "var(--accent-cyan)" : "var(--border-subtle)"}`,
                            borderRadius: "var(--radius-md)",
                            padding: "var(--space-sm)",
                          }}
                        >
                          <div style={{ position: "relative" }}>
                            <button
                              type="button"
                              onClick={() => openLightbox(images, index)}
                              title="Open full view"
                              style={{ display: "block", width: "100%", padding: 0, border: "none", background: "transparent", cursor: "zoom-in", borderRadius: "var(--radius-sm)", overflow: "hidden" }}
                            >
                              <img
                                src={getMediaUrl(member.photo_url)}
                                alt={`Face ${index + 1}`}
                                style={{ width: "100%", height: 190, objectFit: "contain", background: "#000", display: "block" }}
                                onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                              />
                              <span style={{ position: "absolute", right: 4, bottom: 4, background: "rgba(0,0,0,0.75)", color: "#fff", borderRadius: 4, fontSize: 10, padding: "1px 5px" }}>
                                ⤢ Full view
                              </span>
                            </button>
                            <label
                              title={isSelected ? "Selected — will be named" : "Not selected — stays in review"}
                              style={{ position: "absolute", top: 6, left: 6, display: "flex", alignItems: "center", gap: 4, background: "rgba(0,0,0,0.75)", borderRadius: 4, padding: "2px 6px", cursor: "pointer", fontSize: 10, color: "#fff", fontWeight: 700 }}
                            >
                              <input
                                type="checkbox"
                                checked={isSelected}
                                onChange={() => toggleFaceSelection(member.person_id)}
                                style={{ margin: 0 }}
                              />
                              {isSelected ? "Match" : "Skip"}
                            </label>
                          </div>
                          <div style={{ fontSize: 10, color: "var(--text-muted)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={(member.camera_ids || []).join(", ")}>
                            📍 {(member.camera_ids || []).join(", ") || "Unknown camera"}
                          </div>
                          <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
                            🕒 {member.last_seen ? new Date(member.last_seen * 1000).toLocaleString() : "Unknown"}
                          </div>
                          <div style={{ display: "flex", alignItems: "center", gap: 4, flexWrap: "wrap" }}>
                            {member.representative && (
                              <span className="chip chip--green" style={{ fontSize: 9, padding: "1px 5px" }} title="Group reference face">
                                ★ reference
                              </span>
                            )}
                            {member.similarity != null && (
                              <span className="chip chip--blue" style={{ fontSize: 9, padding: "1px 5px" }} title="Cosine similarity to the group reference">
                                {Math.round(member.similarity * 100)}% similar
                              </span>
                            )}
                            <span className="chip chip--blue" style={{ fontSize: 9, padding: "1px 5px" }}>
                              {member.event_count || 0} evt
                            </span>
                            {member.body_profile_count > 0 && (
                              <span className="chip chip--green" style={{ fontSize: 9, padding: "1px 5px" }}>
                                👕 {member.body_profile_count}
                              </span>
                            )}
                          </div>
                          <div style={{ display: "flex", gap: 4, marginTop: "auto" }}>
                            {member.latest_snapshot_url && (
                              <button
                                type="button"
                                className="btn btn-ghost btn-xs"
                                style={{ fontSize: 10, padding: "2px 4px", flex: 1 }}
                                onClick={() => openLightbox([{ src: member.latest_snapshot_url, label: `${image?.label || "Face"} — event snapshot` }])}
                              >
                                🖼 Event image
                              </button>
                            )}
                            <button
                              type="button"
                              className="btn btn-ghost btn-xs"
                              disabled={clusterBusy}
                              style={{ fontSize: 10, padding: "2px 6px", color: "var(--accent-red)" }}
                              onClick={() => deleteModalFace(member.person_id)}
                              title="Delete this unwanted face profile"
                            >
                              🗑
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  {namingCluster.members_truncated && (
                    <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                      Showing the first {members.length} faces of this group. Raise the similarity threshold or shorten
                      the review window to make the group smaller.
                    </div>
                  )}

                  <div style={{ display: "flex", flexDirection: "column", gap: "var(--space-md)" }}>
                    <div>
                      <label className="form-label" style={{ fontWeight: 600 }}>Assign to Known Profile or Create New</label>
                      <select
                        className="form-select"
                        value={selectedExistingPersonId}
                        onChange={(e) => {
                          const val = e.target.value;
                          setSelectedExistingPersonId(val);
                          if (val) {
                            const p = people.find(item => item.id === val);
                            if (p) setClusterName(p.name);
                          } else {
                            setClusterName("");
                          }
                        }}
                        style={{ width: "100%" }}
                      >
                        <option value="">➕ Create a new person profile</option>
                        {people.filter(p => p.name).map(p => (
                          <option key={p.id} value={p.id}>
                            👤 {p.name} ({p.reference_count || (p.references ? p.references.length : 0)} known faces)
                          </option>
                        ))}
                      </select>
                    </div>

                    {!selectedExistingPersonId ? (
                      <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: "var(--space-md)", alignItems: "end" }}>
                        <div>
                          <label className="form-label">Full name</label>
                          <input
                            className="form-input"
                            autoFocus
                            required
                            maxLength={100}
                            value={clusterName}
                            onChange={(e) => setClusterName(e.target.value)}
                            placeholder="e.g. Security Guard Ravi"
                            style={{ width: "100%" }}
                          />
                        </div>
                        <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "var(--font-xs)", color: "var(--text-secondary)", paddingBottom: 8 }}>
                          <input
                            type="checkbox"
                            checked={!!namingCluster.muteAfterName}
                            onChange={(e) => setNamingCluster({ ...namingCluster, muteAfterName: e.target.checked })}
                          />
                          Mute alerts after naming (staff)
                        </label>
                      </div>
                    ) : (
                      <div style={{
                        padding: "10px 14px",
                        background: "rgba(16, 185, 129, 0.12)",
                        border: "1px solid rgba(16, 185, 129, 0.35)",
                        borderRadius: "var(--radius-sm)",
                        fontSize: "var(--font-xs)",
                        color: "var(--text-primary)",
                        display: "flex",
                        alignItems: "center",
                        gap: 10
                      }}>
                        <span style={{ fontSize: 18 }}>✓</span>
                        <div>
                          Selected <strong>{selectedFaces.length} sighting{selectedFaces.length > 1 ? "s" : ""}</strong> will be added directly into <strong>{clusterName}</strong>'s profile.
                        </div>
                      </div>
                    )}
                  </div>

                  {error && (
                    <div style={{ padding: "8px 12px", background: "rgba(239, 68, 68, 0.15)", border: "1px solid rgba(239, 68, 68, 0.4)", borderRadius: "var(--radius-sm)", color: "var(--accent-red)", fontSize: "var(--font-xs)", fontWeight: 600 }}>
                      ⚠️ {error}
                    </div>
                  )}

                  <div style={{ display: "flex", justifyContent: "flex-end", gap: "var(--space-sm)" }}>
                    <button type="button" className="btn btn-ghost" disabled={clusterBusy} onClick={closeClusterReview}>
                      Cancel
                    </button>
                    <button
                      type="submit"
                      className="btn btn-primary"
                      disabled={clusterBusy || (!selectedExistingPersonId && !clusterName.trim()) || selectedFaces.length === 0}
                    >
                      {clusterBusy
                        ? <span className="spinner" />
                        : selectedExistingPersonId
                          ? `Add ${selectedFaces.length} sighting${selectedFaces.length > 1 ? "s" : ""} to "${clusterName}"`
                          : `Create profile & merge ${selectedFaces.length} selected`}
                    </button>
                  </div>
                </form>
              </div>
            );
          })()}
        </div>
      )}

      {managePerson && (() => {
        const current = people.find((person) => person.id === managePerson.id) || managePerson;
        const references = Array.isArray(current.references) ? current.references : [];
        const bodyReferences = Array.isArray(current.body_references) ? current.body_references : [];
        const mergeCandidates = people.filter((person) => person.id !== current.id);
        const closeManager = () => { if (!managerBusy) setManagePerson(null); };
        const referenceImages = references.map((reference) => ({
          src: reference.photo_url,
          label: [
            reference.camera_id || "Unknown camera",
            reference.created_at ? new Date(reference.created_at * 1000).toLocaleString() : "",
          ].filter(Boolean).join(" · "),
        }));
        return (
          <div
            role="presentation"
            onClick={closeManager}
            style={{ position: "fixed", inset: 0, zIndex: 1500, background: "rgba(0,0,0,0.72)", display: "flex", alignItems: "center", justifyContent: "center", padding: "var(--space-md)" }}
          >
            <div
              onClick={(e) => e.stopPropagation()}
              className="glass-card"
              style={{ width: "100%", maxWidth: 960, maxHeight: "92vh", overflowY: "auto", padding: "var(--space-xl)", display: "flex", flexDirection: "column", gap: "var(--space-md)" }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "var(--space-md)" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "var(--space-md)", minWidth: 0 }}>
                  <img
                    src={getMediaUrl(current.photo_url)}
                    alt={current.name}
                    style={{ width: 54, height: 54, borderRadius: "50%", objectFit: "cover", border: "2px solid var(--accent-green)", flexShrink: 0 }}
                    onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                  />
                  <div style={{ minWidth: 0 }}>
                    <h3 style={{ margin: 0, fontSize: "var(--font-lg)", fontWeight: 700, color: "var(--text-primary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {current.name}
                    </h3>
                    <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                      {references.length} face photo{references.length === 1 ? "" : "s"} · {bodyReferences.length} body profile{bodyReferences.length === 1 ? "" : "s"} · {current.event_count || 0} events
                    </div>
                  </div>
                </div>
                <button type="button" className="btn btn-ghost btn-xs" onClick={closeManager} disabled={managerBusy} aria-label="Close">
                  ✕
                </button>
              </div>

              <div style={{ background: "rgba(0,0,0,0.22)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", padding: "var(--space-md)", display: "flex", flexDirection: "column", gap: 8 }}>
                <label className="form-label" style={{ margin: 0 }}>Rename this person</label>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <input
                    className="form-input"
                    value={editName}
                    maxLength={100}
                    onChange={(e) => setEditName(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); savePersonName(); } }}
                    style={{ flex: 1, minWidth: 200 }}
                  />
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={managerBusy || !editName.trim() || editName.trim() === current.name}
                    onClick={savePersonName}
                  >
                    {managerBusy ? <span className="spinner" /> : "Save Name"}
                  </button>
                </div>
                <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  Renaming updates all past events. If the name already exists, you can merge this profile into it.
                </div>
              </div>

              {current.duplicate_name_count > 1 && (
                <div style={{ fontSize: 11, color: "#f59e0b", background: "rgba(245,158,11,0.12)", border: "1px solid rgba(245,158,11,0.35)", borderRadius: "var(--radius-sm)", padding: "8px 10px" }}>
                  ⚠ {current.duplicate_name_count} separate profiles currently share this name. Merge the correct one here, then delete wrong face photos below.
                </div>
              )}

              <div style={{ background: "rgba(0,0,0,0.22)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-md)", padding: "var(--space-md)", display: "flex", flexDirection: "column", gap: 8 }}>
                <label className="form-label" style={{ margin: 0 }}>Merge another profile into this one</label>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <select
                    className="form-select"
                    value={mergeTargetId}
                    onChange={(e) => setMergeTargetId(e.target.value)}
                    style={{ flex: 1, minWidth: 200 }}
                  >
                    <option value="">Select the duplicate profile...</option>
                    {mergeCandidates.map((person) => (
                      <option key={person.id} value={person.id}>
                        {person.name} ({person.reference_count || 0} face · {person.body_reference_count || 0} body)
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    disabled={managerBusy || !mergeTargetId}
                    onClick={mergePerson}
                  >
                    Merge Here
                  </button>
                </div>
                <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
                  All face/body references and events move to {current.name}. Review low-agreement photos after merging.
                </div>
              </div>

              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                  <h4 style={{ margin: 0, fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)" }}>
                    Registered Face Photos ({references.length})
                  </h4>
                  <span style={{ fontSize: 10, color: "var(--text-muted)" }}>Click a photo for full view</span>
                </div>
                {references.length === 0 ? (
                  <div style={{ fontSize: 11, color: "var(--text-muted)", padding: "var(--space-md)", textAlign: "center", background: "rgba(0,0,0,0.18)", borderRadius: "var(--radius-sm)" }}>
                    No face photos yet. Add one with “+ Add Face / Body”.
                  </div>
                ) : (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(132px, 1fr))", gap: "var(--space-sm)" }}>
                    {references.map((reference, index) => (
                      <div
                        key={reference.id}
                        style={{
                          border: `1px solid ${reference.suspect ? "rgba(239,68,68,0.5)" : "var(--border-subtle)"}`,
                          background: "var(--bg-surface-raised)",
                          borderRadius: "var(--radius-sm)",
                          padding: 6,
                          display: "flex",
                          flexDirection: "column",
                          gap: 5,
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => openLightbox(referenceImages, index)}
                          title="Open full view"
                          style={{ position: "relative", display: "block", width: "100%", padding: 0, border: "none", background: "transparent", cursor: "zoom-in", borderRadius: "var(--radius-sm)", overflow: "hidden" }}
                        >
                          <img
                            src={getMediaUrl(reference.photo_url)}
                            alt="Face reference"
                            style={{ width: "100%", height: 110, objectFit: "cover", display: "block", background: "rgba(0,0,0,0.3)" }}
                            onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                          />
                          {reference.suspect && (
                            <span style={{ position: "absolute", top: 4, left: 4, background: "rgba(239,68,68,0.9)", color: "#fff", borderRadius: 4, fontSize: 9, padding: "1px 4px", fontWeight: 700 }}>
                              Review photo
                            </span>
                          )}
                        </button>
                        <div style={{ fontSize: 9, color: "var(--text-muted)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={reference.camera_id || "Unknown camera"}>
                          📍 {reference.camera_id || "Unknown camera"}
                        </div>
                        <div style={{ fontSize: 9, color: "var(--text-muted)" }}>
                          {reference.created_at ? new Date(reference.created_at * 1000).toLocaleDateString() : "Unknown date"}
                          {reference.agreement != null && (
                            <span style={{ color: reference.agreement >= 0.35 ? "var(--accent-green)" : "var(--accent-red)", fontWeight: 600 }}>
                              {" "}· {Math.round(reference.agreement * 100)}% agreement
                            </span>
                          )}
                        </div>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          disabled={managerBusy}
                          onClick={() => deleteReference(current, reference)}
                          title="Delete this photo if it belongs to a different person"
                          style={{ fontSize: 10, padding: "2px 4px", color: "var(--accent-red)" }}
                        >
                          🗑 Delete photo
                        </button>
                      </div>
                    ))}
                  </div>
                )}
                <div style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 6 }}>
                  Low agreement can come from blur, lighting, angle, or a different person. These photos are excluded from automatic matching. If you recognize the person, add a sharp, well-lit photo to this profile. Remove a photo only if it belongs to someone else.
                </div>
              </div>

              {bodyReferences.length > 0 && (
                <div>
                  <h4 style={{ margin: "0 0 6px 0", fontSize: "var(--font-sm)", fontWeight: 700, color: "var(--text-primary)" }}>
                    Body / Side Profiles ({bodyReferences.length})
                  </h4>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                    {bodyReferences.map((reference) => (
                      <div key={reference.id} style={{ display: "flex", alignItems: "center", gap: 8, padding: "6px 8px", background: "var(--bg-surface-raised)", border: "1px solid var(--border-subtle)", borderRadius: "var(--radius-sm)", fontSize: 10, color: "var(--text-muted)" }}>
                        <span style={{ flex: 1 }}>
                          👕 {reference.upper_color || "unknown"} / {reference.lower_color || "unknown"}
                          <span style={{ marginLeft: 6 }}>📍 {reference.camera_id || "Unknown camera"}</span>
                          <span style={{ marginLeft: 6 }}>🕒 {reference.created_at ? new Date(reference.created_at * 1000).toLocaleDateString() : "Unknown"}</span>
                        </span>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xs"
                          disabled={managerBusy}
                          onClick={() => deleteBodyReference(current, reference)}
                          style={{ color: "var(--accent-red)" }}
                        >
                          🗑
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {(error || message) && (
                <div style={{
                  padding: "8px 12px",
                  borderRadius: "var(--radius-sm)",
                  fontSize: "var(--font-xs)",
                  fontWeight: 600,
                  background: error ? "rgba(239, 68, 68, 0.15)" : "rgba(16, 185, 129, 0.15)",
                  border: `1px solid ${error ? "rgba(239, 68, 68, 0.4)" : "rgba(16, 185, 129, 0.4)"}`,
                  color: error ? "var(--accent-red)" : "var(--accent-green)",
                }}>
                  {error || message}
                </div>
              )}

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-sm)", flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  disabled={managerBusy}
                  onClick={async () => {
                    await remove(current);
                  }}
                  style={{ color: "var(--accent-red)" }}
                >
                  🗑 Delete Entire Person
                </button>
                <button type="button" className="btn btn-ghost" onClick={closeManager} disabled={managerBusy}>
                  Close
                </button>
              </div>
            </div>
          </div>
        );
      })()}

      {lightbox && (() => {
        const current = lightbox.images[lightbox.index];
        const total = lightbox.images.length;
        const go = (delta) => {
          setLightboxZoom(1);
          setLightbox((prev) => (prev
            ? { ...prev, index: (prev.index + delta + prev.images.length) % prev.images.length }
            : prev));
        };
        const zoomBy = (delta) => setLightboxZoom((prev) => (
          Math.min(5, Math.max(1, Math.round((prev + delta) * 10) / 10))));
        return (
          <div
            role="presentation"
            onClick={() => setLightbox(null)}
            style={{ position: "fixed", inset: 0, zIndex: 2000, background: "rgba(0,0,0,0.94)", display: "flex", flexDirection: "column", padding: "var(--space-md)" }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-md)", color: "#fff" }}>
              <div style={{ fontSize: "var(--font-sm)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {current?.label || "Face"} {total > 1 ? `· ${lightbox.index + 1} of ${total}` : ""}
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                <button type="button" className="btn btn-ghost btn-xs" onClick={() => zoomBy(-0.5)} disabled={lightboxZoom <= 1} style={{ color: "#fff", border: "1px solid rgba(255,255,255,0.25)", minWidth: 34 }} aria-label="Zoom out">
                  −
                </button>
                <span style={{ fontSize: 12, minWidth: 46, textAlign: "center", color: "rgba(255,255,255,0.85)" }}>
                  {Math.round(lightboxZoom * 100)}%
                </span>
                <button type="button" className="btn btn-ghost btn-xs" onClick={() => zoomBy(0.5)} disabled={lightboxZoom >= 5} style={{ color: "#fff", border: "1px solid rgba(255,255,255,0.25)", minWidth: 34 }} aria-label="Zoom in">
                  +
                </button>
                <button type="button" className="btn btn-ghost btn-xs" onClick={() => setLightboxZoom(1)} disabled={lightboxZoom === 1} style={{ color: "#fff", border: "1px solid rgba(255,255,255,0.25)" }}>
                  Fit
                </button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setLightbox(null)} style={{ color: "#fff", flexShrink: 0 }}>
                  ✕ Close (Esc)
                </button>
              </div>
            </div>
            <div
              style={{ position: "relative", flex: 1, minHeight: 0, display: "flex", alignItems: "center", justifyContent: "center" }}
              onClick={(e) => e.stopPropagation()}
            >
              {total > 1 && (
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => go(-1)}
                  aria-label="Previous face"
                  style={{ position: "absolute", left: 0, top: "50%", transform: "translateY(-50%)", zIndex: 3, color: "#fff", fontSize: 28, background: "rgba(0,0,0,0.4)" }}
                >
                  ‹
                </button>
              )}
              <div style={{ flex: 1, minWidth: 0, minHeight: 0, height: "100%", overflow: "auto", display: "flex", background: "rgba(0,0,0,0.25)", borderRadius: "var(--radius-sm)" }}>
                <img
                  src={current?.src}
                  alt={current?.label || "Full view"}
                  title={lightboxZoom > 1 ? "Click to fit" : "Click to zoom 2.5×"}
                  onClick={() => setLightboxZoom((prev) => (prev === 1 ? 2.5 : 1))}
                  style={{
                    display: "block",
                    margin: "auto",
                    width: lightboxZoom === 1 ? "auto" : `${lightboxZoom * 100}%`,
                    maxWidth: lightboxZoom === 1 ? "100%" : "none",
                    maxHeight: lightboxZoom === 1 ? "100%" : "none",
                    objectFit: "contain",
                    cursor: lightboxZoom === 1 ? "zoom-in" : "zoom-out",
                    borderRadius: "var(--radius-sm)",
                    boxShadow: "0 8px 40px rgba(0,0,0,0.6)",
                  }}
                  onError={(e) => { e.currentTarget.src = "/scanalitix-icon.webp"; }}
                />
              </div>
              {total > 1 && (
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => go(1)}
                  aria-label="Next face"
                  style={{ position: "absolute", right: 0, top: "50%", transform: "translateY(-50%)", zIndex: 3, color: "#fff", fontSize: 28, background: "rgba(0,0,0,0.4)" }}
                >
                  ›
                </button>
              )}
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "var(--space-md)", color: "#fff", minHeight: 36 }} onClick={(e) => e.stopPropagation()}>
              <span style={{ fontSize: 11, color: "rgba(255,255,255,0.6)" }}>
                Click image or use + / − to zoom · ← / → browse · Esc close
              </span>
              <div style={{ display: "flex", gap: "var(--space-xs)" }}>
                {total > 1 && (
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => go(1)}
                    style={{ color: "#fff", border: "1px solid rgba(255,255,255,0.25)" }}
                  >
                    Next face ›
                  </button>
                )}
                {current?.eventSrc && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => openLightbox([{ src: current.eventSrc, label: "Event snapshot" }])}
                  >
                    🖼 Open event image
                  </button>
                )}
              </div>
            </div>
          </div>
        );
      })()}
    </div>
  );
}
