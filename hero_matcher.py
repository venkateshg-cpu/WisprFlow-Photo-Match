#!/usr/bin/env python3
"""
Wispr Flow Mixer -- hero-shot matcher.

What it does:
  Takes one labeled headshot per attendee (their reference face) and all the
  candid event photos, finds every photo each person appears in, ranks them,
  and drops each person's shots into their own folder (best shot = 01_hero).

Inputs (folders you populate first):
  refs/      one headshot per attendee, filename = <email>.jpg
  candids/   every event photo
  names.csv  (optional) two columns: email,name  -- used to label the folders

Outputs:
  matched/<Name (email)>/01_hero_*.jpg, 02_alt_*.jpg ...   ranked copies per person
  hero_matches.csv   email, best hero photo, score, num_matches, alternates
  no_match.csv       attendees with no usable shot

Engine: face_recognition (dlib). Free, runs locally on CPU.
Install:  pip install face_recognition          (this pulls in numpy + Pillow too)
No OpenCV needed. If the dlib build fails, run `pip install cmake` and retry, or
switch to the insightface variant noted at the bottom.
"""

import os
import re
import csv
import glob
import shutil
from collections import defaultdict

import numpy as np
import face_recognition

# ---------- CONFIG ----------
REFS_DIR        = "refs"
CANDIDS_DIR     = "candids"
NAMES_CSV       = "names.csv"
OUT_DIR         = "matched"
OUT_MATCHES     = "hero_matches.csv"
OUT_NOMATCH     = "no_match.csv"

MATCH_TOLERANCE = 0.55             # lower = stricter. dlib default is 0.6
MAX_PER_PERSON  = 10               # ranked shots copied into each person's folder

W_CONFIDENCE    = 1.0
W_FACE_SIZE     = 1.2
W_SHARPNESS     = 0.6
W_CENTERED      = 0.4
# ----------------------------

IMG_EXT = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG")


def load_image_files(folder):
    files = []
    for e in IMG_EXT:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(set(files))


def email_from_filename(path):
    return os.path.splitext(os.path.basename(path))[0].strip().lower()


def sanitize(s):
    return re.sub(r'[\\/:*?"<>|]+', "_", s).strip() or "unknown"


def load_names(path):
    names = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and "@" in row[0]:
                    names[row[0].strip().lower()] = row[1].strip()
    return names


def to_gray(rgb):
    return rgb[..., :3] @ np.array([0.299, 0.587, 0.114])


def sharpness(rgb_crop):
    # variance of a discrete Laplacian -- higher = sharper. pure numpy, no cv2.
    if rgb_crop.size == 0 or min(rgb_crop.shape[:2]) < 3:
        return 0.0
    g = to_gray(rgb_crop)
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
           - 4.0 * g[1:-1, 1:-1])
    return float(lap.var())


def build_reference_encodings(refs_dir):
    refs, skipped = {}, []
    for path in load_image_files(refs_dir):
        email = email_from_filename(path)
        img = face_recognition.load_image_file(path)
        locs = face_recognition.face_locations(img, model="hog")
        if not locs:
            skipped.append(email)
            continue
        locs.sort(key=lambda b: (b[2] - b[0]) * (b[1] - b[3]), reverse=True)
        refs[email] = face_recognition.face_encodings(img, [locs[0]])[0]
    return refs, skipped


def main():
    names = load_names(NAMES_CSV)

    print("Loading reference faces...")
    refs, skipped_refs = build_reference_encodings(REFS_DIR)
    print(f"  usable references: {len(refs)}  |  ref pics with no detectable face: {len(skipped_refs)}")

    ref_emails = list(refs.keys())
    ref_encs = np.array([refs[e] for e in ref_emails]) if refs else np.empty((0, 128))

    candidates = defaultdict(list)

    candid_files = load_image_files(CANDIDS_DIR)
    print(f"Scanning {len(candid_files)} event photos...")

    for i, path in enumerate(candid_files, 1):
        img = face_recognition.load_image_file(path)
        h, w = img.shape[:2]
        locs = face_recognition.face_locations(img, model="hog")
        if not locs or len(ref_encs) == 0:
            if i % 50 == 0:
                print(f"  ...{i}/{len(candid_files)}")
            continue
        encs = face_recognition.face_encodings(img, locs)

        for (top, right, bottom, left), enc in zip(locs, encs):
            dists = face_recognition.face_distance(ref_encs, enc)
            j = int(np.argmin(dists))
            if dists[j] > MATCH_TOLERANCE:
                continue
            email = ref_emails[j]

            face_area = ((right - left) * (bottom - top)) / float(w * h)
            cx, cy = (left + right) / 2.0, (top + bottom) / 2.0
            max_d = ((w / 2) ** 2 + (h / 2) ** 2) ** 0.5
            off_center = (((cx - w / 2) ** 2 + (cy - h / 2) ** 2) ** 0.5) / max_d
            crop = img[max(top, 0):bottom, max(left, 0):right]

            candidates[email].append({
                "photo": os.path.basename(path),
                "src": path,
                "confidence": 1.0 - float(dists[j]),
                "face_area": float(face_area),
                "sharpness": sharpness(crop),
                "off_center": float(off_center),
            })

        if i % 50 == 0:
            print(f"  ...{i}/{len(candid_files)}")

    all_sharp = [c["sharpness"] for lst in candidates.values() for c in lst]
    max_sharp = max(all_sharp) if all_sharp else 1.0

    def score(c):
        return (W_CONFIDENCE * c["confidence"]
                + W_FACE_SIZE * c["face_area"]
                + W_SHARPNESS * (c["sharpness"] / max_sharp)
                - W_CENTERED * c["off_center"])

    os.makedirs(OUT_DIR, exist_ok=True)
    matched, no_match = [], []

    for email in ref_emails:
        shots = candidates.get(email, [])
        if not shots:
            no_match.append(email)
            continue
        shots.sort(key=score, reverse=True)

        label = f"{sanitize(names[email])} ({email})" if email in names else sanitize(email)
        pdir = os.path.join(OUT_DIR, label)
        os.makedirs(pdir, exist_ok=True)
        for rank, c in enumerate(shots[:MAX_PER_PERSON], 1):
            tag = "hero" if rank == 1 else "alt"
            stem, ext = os.path.splitext(c["photo"])
            try:
                shutil.copy2(c["src"], os.path.join(pdir, f"{rank:02d}_{tag}_{stem}{ext}"))
            except Exception as e:
                print(f"  copy failed for {c['src']}: {e}")

        row = {"email": email, "hero_photo": shots[0]["photo"],
               "score": round(score(shots[0]), 3), "num_matches": len(shots)}
        for k in range(3):
            row[f"alt{k + 1}"] = shots[k + 1]["photo"] if len(shots) > k + 1 else ""
        matched.append(row)

    with open(OUT_MATCHES, "w", newline="") as f:
        cols = ["email", "hero_photo", "score", "num_matches", "alt1", "alt2", "alt3"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(matched)

    with open(OUT_NOMATCH, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["email", "reason"])
        for e in no_match:
            wr.writerow([e, "no candid found"])
        for e in skipped_refs:
            wr.writerow([e, "reference pic had no detectable face"])

    print(f"\nDone. {len(matched)} matched into folders under '{OUT_DIR}/', "
          f"{len(no_match) + len(skipped_refs)} to fallback.")
    print(f"  -> {OUT_MATCHES}\n  -> {OUT_NOMATCH}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# If dlib / face_recognition won't install, switch to insightface (pip-only,
# no compiler). Load images with face_recognition.load_image_file or PIL -> numpy:
#   pip install insightface onnxruntime
#   from insightface.app import FaceAnalysis
#   app = FaceAnalysis(name="buffalo_l"); app.prepare(ctx_id=-1)   # CPU
#   faces = app.get(img)          # each face: .bbox, .normed_embedding (512-d)
# Match by cosine similarity (> ~0.35) instead of face_distance; rest is identical.
# ---------------------------------------------------------------------------
