import os
import uuid
import json
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import scipy.signal
from typing import Tuple, List, Dict, Any
from datetime import datetime

# result and upload dirs
RESULTS_DIR = os.environ.get("RESULTS_DIR", "./results")
os.makedirs(RESULTS_DIR, exist_ok=True)

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Krumhansl profiles for correlation-based key finding (relative weights)
KRUMHANSL_MAJOR_PROFILE = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
KRUMHANSL_MINOR_PROFILE = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])

# solfa mappings
SOLFA_MAJOR = {0:"do", 2:"re", 4:"mi", 5:"fa", 7:"so", 9:"la", 11:"ti"}
SOLFA_MINOR = {0:"do", 2:"re", 3:"me", 5:"fa", 7:"so", 8:"le", 10:"te"}


# -------------------
# Pitch & smoothing
# -------------------
def freq_to_midi_float(freq_array: np.ndarray) -> np.ndarray:
    """Convert frequency array (Hz) to MIDI floats; unvoiced -> np.nan"""
    f = np.array(freq_array, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        midi = 69 + 12 * np.log2(f / 440.0)
    midi[~np.isfinite(midi)] = np.nan
    return midi

def midi_to_note_name(midi_int: int) -> str:
    return NOTE_NAMES[midi_int % 12]

def smooth_pitch(f0_hz: np.ndarray, kernel_size: int = 15) -> np.ndarray:
    """Smooth pitch contour to remove vibrato and jitter."""
    f0_smooth = np.copy(f0_hz)
    f0_smooth[f0_smooth <= 0] = np.nan
    s = pd.Series(f0_smooth)
    s = s.interpolate(limit_direction='both').fillna(method='bfill').fillna(method='ffill')
    smoothed = scipy.signal.medfilt(s.to_numpy(), kernel_size=kernel_size)
    return smoothed


def pick_pitch_extractor():
    try:
        import crepe
        return "crepe"
    except Exception:
        return "pyin"

def pitch_frames(y: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return times, f0 (Hz), confidence using crepe or pyin."""
    extractor = pick_pitch_extractor()
    if extractor == "crepe":
        import crepe
        audio32 = (y / np.max(np.abs(y))).astype('float32') if np.max(np.abs(y))>0 else y.astype('float32')
        time, f0, confidence, _ = crepe.predict(audio32, sr, viterbi=True, model_capacity="tiny")
        times = np.arange(len(f0)) * 0.01
        f0 = np.where(f0 <= 0.0, np.nan, f0)
        return times, f0.astype(float), confidence.astype(float)
    else:
        fmin = librosa.note_to_hz('C2')
        fmax = librosa.note_to_hz('C7')
        f0, _, voiced_prob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=256)
        times = librosa.times_like(f0, sr=sr, hop_length=256)
        f0 = np.array([np.nan if v is None else v for v in f0], dtype=float)
        confidence = np.array([float(p) for p in (voiced_prob if voiced_prob is not None else np.zeros_like(f0))], dtype=float)
        return times, f0, confidence


# -------------------
# Key detection
# -------------------
def chroma_correlation_key(y: np.ndarray, sr: int) -> Dict[str, Any]:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    best = None
    for tonic in range(12):
        maj = np.roll(KRUMHANSL_MAJOR_PROFILE, tonic)
        minp = np.roll(KRUMHANSL_MINOR_PROFILE, tonic)
        try:
            score_maj = np.corrcoef(chroma_mean, maj)[0,1]
        except Exception:
            score_maj = 0.0
        try:
            score_min = np.corrcoef(chroma_mean, minp)[0,1]
        except Exception:
            score_min = 0.0
        if best is None or max(score_maj, score_min) > best[2]:
            mode = "major" if score_maj >= score_min else "minor"
            score = score_maj if mode == "major" else score_min
            best = (tonic, mode, float(score))
    return {"method":"chroma_correlation","tonic_idx":int(best[0]), "mode":best[1], "score":float(best[2])}


def melody_pitch_histogram_key(melody_freqs: np.ndarray) -> Dict[str, Any]:
    f0_valid = melody_freqs[np.isfinite(melody_freqs) & (melody_freqs > 0)]
    if f0_valid.size == 0:
        return {"method":"melody_histogram","tonic_idx":None,"mode":None,"score":0.0}
    midi = 69 + 12 * np.log2(f0_valid / 440.0)
    pitch_classes = np.round(midi).astype(int) % 12
    hist = np.bincount(pitch_classes, minlength=12).astype(float)
    hist = hist / np.sum(hist)
    best = None
    for tonic in range(12):
        maj = np.roll(KRUMHANSL_MAJOR_PROFILE, tonic)
        minp = np.roll(KRUMHANSL_MINOR_PROFILE, tonic)
        try:
            score_maj = np.corrcoef(hist, maj / np.sum(maj))[0,1]
        except Exception:
            score_maj = 0.0
        try:
            score_min = np.corrcoef(hist, minp / np.sum(minp))[0,1]
        except Exception:
            score_min = 0.0
        if best is None or max(score_maj, score_min) > best[2]:
            mode = "major" if score_maj >= score_min else "minor"
            score = score_maj if mode == "major" else score_min
            best = (tonic, mode, float(score))
    return {"method":"melody_histogram","tonic_idx":int(best[0]), "mode":best[1], "score":float(best[2])}


def sectional_votes(y: np.ndarray, sr: int, segment_sec: float = 8.0) -> Dict[str, Any]:
    duration = librosa.get_duration(y=y, sr=sr)
    votes = {}
    for start in np.arange(0, duration, segment_sec):
        end = min(duration, start + segment_sec)
        seg = y[int(start*sr):int(end*sr)]
        if seg.size < 512:
            continue
        res = chroma_correlation_key(seg, sr)
        key = (res["tonic_idx"], res["mode"])
        votes[key] = votes.get(key, 0) + 1
    if not votes:
        return {"method":"sectional","votes":{}, "consensus":None}
    consensus = max(votes.items(), key=lambda kv: kv[1])[0]
    return {"method":"sectional","votes":{f"{NOTE_NAMES[k[0]]}_{k[1]}":v for k,v in votes.items()}, "consensus":{"tonic_idx":int(consensus[0]), "mode":consensus[1]}}


def robust_key_detection(y: np.ndarray, sr: int, melody_times: np.ndarray = None, melody_freqs: np.ndarray = None) -> Dict[str, Any]:
    results = [chroma_correlation_key(y, sr)]
    if melody_freqs is not None:
        results.append(melody_pitch_histogram_key(melody_freqs))
    c = sectional_votes(y, sr)
    results.append(c)

    vote_scores = {}
    for r in results:
        if r.get("method") in ("chroma_correlation","melody_histogram"):
            k = (r["tonic_idx"], r["mode"])
            vote_scores[k] = vote_scores.get(k, 0.0) + max(0.0, float(r.get("score", 0.0)))
    sect = c.get("consensus")
    if sect:
        k = (sect["tonic_idx"], sect["mode"])
        vote_scores[k] = vote_scores.get(k, 0.0) + 1.0

    if not vote_scores:
        return {"tonic_idx":None,"tonic":None,"mode":None,"confidence":0.0,"votes":{}, "reasons":results}

    best_k, best_val = max(vote_scores.items(), key=lambda kv: kv[1])
    total = sum(vote_scores.values())
    confidence = float(best_val / total) if total > 0 else 0.0
    tonic_idx, mode = best_k
    return {
        "tonic_idx":int(tonic_idx),
        "tonic": NOTE_NAMES[int(tonic_idx)],
        "mode": mode,
        "confidence": confidence,
        "votes": {f"{NOTE_NAMES[k[0]]}_{k[1]}": float(v) for k,v in vote_scores.items()},
        "reasons": results
    }


# -------------------
# Improved note collapsing
# -------------------
def collapse_frames_to_notes(times, midi_floats, confidences, min_duration_s=0.15, pitch_tolerance=0.5):
    """Merge consecutive stable frames into musical note events."""
    notes = []
    if len(midi_floats) == 0:
        return notes

    start = 0
    last_pitch = midi_floats[0]

    for i in range(1, len(midi_floats)):
        if np.isnan(midi_floats[i]) or abs(midi_floats[i] - last_pitch) > pitch_tolerance:
            dur = times[i] - times[start]
            if dur >= min_duration_s:
                segment = midi_floats[start:i]
                confs = confidences[start:i]
                midi_avg = np.nanmean(segment)
                conf_avg = np.nanmean(confs)
                notes.append({
                    "midi": int(np.round(midi_avg)),
                    "confidence": float(conf_avg),
                    "start": float(times[start]),
                    "end": float(times[i]),
                    "duration": float(dur)
                })
            start = i
        last_pitch = midi_floats[i]

    return notes


# -------------------
# Solfa mapping
# -------------------
def get_solfa_for_midi(midi_int: int, tonic_idx: int, mode: str) -> Tuple[str,bool,int]:
    semitone = (midi_int - tonic_idx) % 12
    if mode == "major":
        solfa = SOLFA_MAJOR.get(semitone)
    else:
        solfa = SOLFA_MINOR.get(semitone)
    return (solfa if solfa else "—", solfa is not None, int(semitone))


# -------------------
# Main analysis
# -------------------
def analyze_file(filepath: str) -> Dict[str, Any]:
    import tempfile, shutil, subprocess

    separated_vocal_file = None

    try:
        tmp_out = os.path.join(tempfile.gettempdir(), "demucs_out")
        os.makedirs(tmp_out, exist_ok=True)

        subprocess.run(["demucs", "--two-stems", "vocals", "--device", "cpu", "-o", tmp_out, filepath], check=True)

        base = os.path.splitext(os.path.basename(filepath))[0]
        model_name = "htdemucs"
        vocal_path = os.path.join(tmp_out, model_name, base, "vocals.wav")

        if os.path.exists(vocal_path):
            result_id_vocal = str(uuid.uuid4())
            permanent_vocal_path = os.path.join(RESULTS_DIR, f"{result_id_vocal}_vocals.wav")
            shutil.copy(vocal_path, permanent_vocal_path)
            y, sr = librosa.load(permanent_vocal_path, sr=22050, mono=True)
            separated_vocal_file = os.path.basename(permanent_vocal_path)
        else:
            y, sr = librosa.load(filepath, sr=22050, mono=True)
    except Exception as e:
        print(f"[WARN] Demucs failed, using full mix: {e}")
        y, sr = librosa.load(filepath, sr=22050, mono=True)

    # --- Pitch estimation ---
    times, f0_hz, confidences = pitch_frames(y, sr)
    f0_hz = smooth_pitch(f0_hz)
    midi_floats = freq_to_midi_float(f0_hz)

    # --- Note collapsing ---
    note_events = collapse_frames_to_notes(times, midi_floats, confidences)

    # --- Key detection ---
    key_decision = robust_key_detection(y, sr, melody_times=times, melody_freqs=f0_hz)
    tonic_idx = key_decision.get("tonic_idx", 0)
    mode = key_decision.get("mode", "major")

    # --- Enrich notes with solfa ---
    enriched_notes = []
    for ev in note_events:
        midi = ev["midi"]
        note_name = midi_to_note_name(midi)
        solfa, is_diatonic, semitone = get_solfa_for_midi(midi, tonic_idx, mode)
        ev.update({
            "note_name": note_name,
            "solfa": solfa,
            "is_diatonic": is_diatonic,
            "semitone_from_tonic": int(semitone)
        })
        enriched_notes.append(ev)

    # --- Final result ---
    result_id = str(uuid.uuid4())
    result = {
        "id": result_id,
        "source_file": os.path.basename(filepath),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "tonic": key_decision.get("tonic"),
        "mode": mode,
        "confidence": float(key_decision.get("confidence", 0.0)),
        "notes": enriched_notes,
        "flag_for_review": key_decision.get("confidence", 0.0) < 0.65,
        "separated_vocal_file": separated_vocal_file
    }

    outpath = os.path.join(RESULTS_DIR, f"{result_id}.json")
    with open(outpath, "w") as f:
        json.dump(result, f, indent=2)

    return result

# def analyze_file(filepath: str) -> Dict[str, Any]:
#     """
#     Main analysis entry (no vocal separation).
#     Saves result to RESULTS_DIR/{result_id}.json and returns result dict.
#     """
#     # --- Step 1: Load full audio file ---
#     y, sr = librosa.load(filepath, sr=22050, mono=True)

#     # --- Step 2: Pitch analysis ---
#     times, f0_hz, confidences = pitch_frames(y, sr)
#     midi_floats = freq_to_midi_float(f0_hz)
#     note_events = collapse_frames_to_notes(times, midi_floats, confidences, min_duration_s=0.06)

#     # --- Step 3: Key detection ---
#     key_decision = robust_key_detection(y, sr, melody_times=times, melody_freqs=f0_hz)

#     tonic_idx = key_decision.get("tonic_idx") if key_decision.get("tonic_idx") is not None else 0
#     mode = key_decision.get("mode") if key_decision.get("mode") is not None else "major"

#     # --- Step 4: Enrich notes with solfa ---
#     enriched_notes = []
#     for ev in note_events:
#         midi = ev["midi"]
#         note_name = midi_to_note_name(midi)
#         solfa, is_diatonic, semitone = get_solfa_for_midi(midi, tonic_idx, mode)
#         ev.update({
#             "note_name": note_name,
#             "solfa": solfa,
#             "is_diatonic": is_diatonic,
#             "semitone_from_tonic": int(semitone)
#         })
#         enriched_notes.append(ev)

#     # --- Step 5: Final-note heuristic ---
#     final_tonic_override = None
#     final_note_pc = melodic_final_note_tonic(enriched_notes)
#     if final_note_pc is not None:
#         detected_idx = key_decision.get("tonic_idx")
#         detected_mode = key_decision.get("mode")
#         rel_minor_idx = (detected_idx + 9) % 12 if detected_idx is not None else None
#         if detected_idx is not None and final_note_pc == rel_minor_idx and detected_mode == "major":
#             final_tonic_override = {"tonic_idx": int(rel_minor_idx), "mode":"minor", "reason":"final_note_matches_relative_minor"}
#         elif detected_idx is not None and final_note_pc == detected_idx:
#             final_tonic_override = None

#     if final_tonic_override:
#         key_decision["tonic_idx"] = final_tonic_override["tonic_idx"]
#         key_decision["tonic"] = NOTE_NAMES[final_tonic_override["tonic_idx"]]
#         key_decision["mode"] = final_tonic_override["mode"]
#         tonic_idx = key_decision["tonic_idx"]
#         mode = key_decision["mode"]
#         for ev in enriched_notes:
#             s, d, sem = get_solfa_for_midi(ev["midi"], tonic_idx, mode)
#             ev["solfa"] = s
#             ev["is_diatonic"] = d
#             ev["semitone_from_tonic"] = int(sem)
#         key_decision["overrode_with_final_note"] = True
#         key_decision["override_reason"] = final_tonic_override.get("reason")

#     # --- Step 6: Confidence and flag ---
#     confidence = key_decision.get("confidence", 0.0) if key_decision else 0.0
#     flag_for_review = confidence < 0.65

#     # --- Step 7: Assemble result ---
#     result_id = str(uuid.uuid4())
#     result = {
#         "id": result_id,
#         "source_file": os.path.basename(filepath),
#         "created_at": datetime.utcnow().isoformat() + "Z",
#         "tonic": key_decision.get("tonic") if key_decision else None,
#         "tonic_idx": int(key_decision.get("tonic_idx")) if key_decision and key_decision.get("tonic_idx") is not None else None,
#         "mode": key_decision.get("mode") if key_decision else None,
#         "confidence": float(confidence),
#         "votes": key_decision.get("votes") if key_decision else {},
#         "reasons": key_decision.get("reasons") if key_decision else [],
#         "flag_for_review": bool(flag_for_review),
#         "notes": enriched_notes
#     }

#     # --- Step 8: Save result ---
#     outpath = os.path.join(RESULTS_DIR, f"{result_id}.json")
#     with open(outpath, "w") as f:
#         json.dump(result, f, indent=2)

#     return result
