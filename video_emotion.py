import cv2
from fer import FER
from typing import Optional, Dict
import numpy as np

_detector = None

def _get():
    global _detector
    if _detector is None:
        _detector = FER(mtcnn=True)  # lightweight; uses mtcnn for face detection
    return _detector

def _sample_frames(video_path: str, max_frames: int = 12):
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // max_frames) if total else 2
    idx = 0
    ok = True
    while ok and len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok: break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames

def analyze_video_emotion(video_path: str) -> Optional[Dict]:
    frames = _sample_frames(video_path)
    if not frames:
        return None
    det = _get()
    votes = {}
    count = 0
    for fr in frames:
        try:
            preds = det.detect_emotions(fr)  # list of faces with emotions dict
            if not preds: 
                continue
            # take the strongest face per frame
            emo = preds[0]["emotions"]
            lab = max(emo, key=emo.get)  # label with highest prob
            votes[lab] = votes.get(lab, 0) + 1
            count += 1
        except Exception:
            continue
    if not votes:
        return None
    label = sorted(votes.items(), key=lambda x: x[1], reverse=True)[0][0]
    return {"label": label, "frames_used": count, "votes": votes}
