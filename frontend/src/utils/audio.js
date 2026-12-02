/* ── Web Audio Synthesizer: Enterprise Alert Chime Engine ──────────────── */
let _audioCtx = null;

export function playAlertChime(severity = 'medium') {
  try {
    const isMuted = localStorage.getItem("alert_sound_muted") === "true";
    if (isMuted) return;

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return;
    if (!_audioCtx) {
      _audioCtx = new AudioContextClass();
    }
    if (_audioCtx.state === "suspended") {
      _audioCtx.resume().catch(() => {});
    }

    const now = _audioCtx.currentTime;
    const sev = String(severity || 'medium').toLowerCase();

    if (sev === 'critical' || sev === 'high') {
      // High-Priority Alert: Ascending Triple Siren (880Hz -> 1046.5Hz -> 1318.5Hz)
      const freqs = [880.0, 1046.5, 1318.5];
      freqs.forEach((freq, idx) => {
        const osc = _audioCtx.createOscillator();
        const gain = _audioCtx.createGain();
        const start = now + (idx * 0.10);
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(freq, start);
        gain.gain.setValueAtTime(0.001, start);
        gain.gain.exponentialRampToValueAtTime(0.28, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.12);
        osc.connect(gain);
        gain.connect(_audioCtx.destination);
        osc.start(start);
        osc.stop(start + 0.13);
      });
    } else {
      // Standard Alert: Dual-Tone Security Chime (587.33Hz -> 880Hz)
      const osc1 = _audioCtx.createOscillator();
      const gain1 = _audioCtx.createGain();
      osc1.type = "sine";
      osc1.frequency.setValueAtTime(587.33, now);
      gain1.gain.setValueAtTime(0.001, now);
      gain1.gain.exponentialRampToValueAtTime(0.22, now + 0.02);
      gain1.gain.exponentialRampToValueAtTime(0.001, now + 0.14);
      osc1.connect(gain1);
      gain1.connect(_audioCtx.destination);
      osc1.start(now);
      osc1.stop(now + 0.15);

      const osc2 = _audioCtx.createOscillator();
      const gain2 = _audioCtx.createGain();
      osc2.type = "sine";
      osc2.frequency.setValueAtTime(880.0, now + 0.11);
      gain2.gain.setValueAtTime(0.001, now + 0.11);
      gain2.gain.exponentialRampToValueAtTime(0.26, now + 0.13);
      gain2.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
      osc2.connect(gain2);
      gain2.connect(_audioCtx.destination);
      osc2.start(now + 0.11);
      osc2.stop(now + 0.36);
    }
  } catch (err) {
    console.debug("Chime playback notice:", err);
  }
}
