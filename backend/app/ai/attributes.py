"""Associate model observations with the correct tracked region, plus approximate clothing color."""
import cv2
import numpy as np


def overlap_fraction(box, region):
    if not box or not region or len(box) < 4 or len(region) < 4:
        return 0.0
    x, y, w, h = [float(v) for v in box[:4]]
    rx, ry, rw, rh = [float(v) for v in region[:4]]
    if w <= 0 or h <= 0 or rw <= 0 or rh <= 0:
        return 0.0
    intersection = max(0.0, min(x+w, rx+rw)-max(x,rx)) * max(0.0, min(y+h, ry+rh)-max(y,ry))
    return intersection / max(1.0, min(w*h, rw*rh))


def person_weapon_candidate(detection, person_boxes):
    if str(detection.get("class_name", "")).lower() not in {"gun", "knife", "stick", "weapon", "scissors"}:
        return False
    box = detection.get("bbox")
    if not box or len(box) != 4 or float(detection.get("confidence") or 0) < 0.70:
        return False
    center_y = box[1] + box[3] / 2
    return any(center_y <= y + height * 0.82 and overlap_fraction(box, [x, y, width, height]) >= 0.25
               for x, y, width, height in person_boxes)


def helmet_observation(detection, person_box):
    box = detection.get("bbox")
    if not box or len(box) != 4 or overlap_fraction(box, person_box) < 0.35:
        return None
    relative_y = (box[1] + box[3] / 2 - person_box[1]) / max(1.0, person_box[3])
    if relative_y > 0.30:
        return {**detection, "class_name": "Helmet (carried)"}
    return detection


def associated_results(results, bbox):
    return {mid: [d for d in detections if len(d.get('bbox', [])) == 4 and overlap_fraction(d['bbox'], bbox) >= .6]
            for mid, detections in (results or {}).items()}


def gender_observations(detections):
    """Keep face-orientation labels separate from model-estimated gender."""
    scores = {}
    face_views = {}
    for detection in detections:
        label = detection.get('class_name', '').lower()
        score = float(detection.get('confidence') or 0)
        if label in ('male', 'female'):
            scores[label] = max(scores.get(label, 0), score)
        elif label in ('m_side_face', 'f_side_face', 'm_face', 'f_face'):
            view = 'side' if 'side' in label else 'frontal'
            face_views[view] = max(face_views.get(view, 0), score)
    attributes = {}
    if face_views:
        attributes['face_view_estimate'] = max(face_views, key=face_views.get)
    if scores:
        strongest = max(scores, key=scores.get)
        other = 'female' if strongest == 'male' else 'male'
        if scores[strongest] >= .65 and scores[strongest] - scores.get(other, 0) >= .15:
            attributes.update(gender=strongest.capitalize(), gender_confidence=scores[strongest])
    return attributes


# Body-relative placement for safety-gear items, as fractions of the person
# box: (x, y, width, height). Calibrated to human anatomical proportions:
# - Helmet: top crown of head (0% to 14% height)
# - Mask: lower face / nose & mouth (5% to 15% height)
# - Vest: upper torso / chest (16% to 52% height)
# - Gloves: hands at sides, from wrists to fingertips (52% to 68% height)
#           Split into left and right hand regions for accuracy
# - Shoes: feet at floor level (85% to 100% height)
#          Split into left and right foot regions for accuracy
PPE_REGIONS = {
    'helmet': (0.28, 0.00, 0.44, 0.14),
    'mask': (0.30, 0.05, 0.40, 0.10),
    'vest': (0.15, 0.16, 0.70, 0.36),
    'gloves': (0.05, 0.52, 0.90, 0.15),
    'shoes': (0.12, 0.90, 0.76, 0.10),
}


def ppe_region(person_box, kind):
    """Anchor a safety-gear item to the matching body region of a person.

    Measured on live events, "No Gloves" boxes landed above the wearer's head
    and "No Helmet" boxes covered half the torso, so the item is drawn on the
    hands/head/etc. of the person it belongs to instead of the model's box.
    """
    x, y, w, h = [float(v) for v in person_box[:4]]
    fx, fy, fw, fh = PPE_REGIONS.get(kind, (0.0, 0.0, 1.0, 1.0))
    return [x + w * fx, y + h * fy, max(1.0, w * fw), max(1.0, h * fh)]


def containing_person_box(det_box, person_boxes):
    """The person a safety-gear detection belongs to, or None.

    Uses the detection's centre with a vertical tolerance, because the item box
    itself can sit above the head or beside the body and still describe that
    person. A lone person in frame always wins.
    """
    if not det_box or len(det_box) != 4 or not person_boxes:
        return None
    cx = float(det_box[0]) + float(det_box[2]) / 2.0
    cy = float(det_box[1]) + float(det_box[3]) / 2.0
    best = None
    best_score = -1.0
    for box in person_boxes:
        if not box or len(box) != 4:
            continue
        x, y, w, h = [float(v) for v in box]
        if (x - 0.15 * w) <= cx <= (x + 1.15 * w) and (y - 0.15 * h) <= cy <= (y + 1.15 * h):
            score = overlap_fraction(det_box, box)
            if score > best_score:
                best, best_score = box, score
    if best is None and len(person_boxes) == 1:
        box = person_boxes[0]
        if box and len(box) >= 4:
            x, y, w, h = [float(v) for v in box[:4]]
            pcx, pcy = x + w / 2.0, y + h / 2.0
            dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
            max_dim = max(w, h, 100.0)
            if dist <= max_dim * 1.5:
                return box
        return None
    return best


# Garment colour anchors in CIELAB (L, a, b). Thresholds on a pixel median
# mislabelled dark jackets over blue jeans as brown: the warm indoor cast, the
# dark pixels (whose hue is noise) and the jeans all averaged into one
# orange-ish value. Each pixel now votes for the nearest anchor under light
# that is close to neutral, and unsaturated pixels vote for black/grey/white.
_GARMENT_ANCHORS = {
    'black': (18.0, 0.0, 0.0),
    'gray': (54.0, 0.0, 0.0),
    'white': (92.0, 0.0, 0.0),
    'red': (42.0, 50.0, 32.0),
    'orange': (68.0, 40.0, 62.0),
    'brown': (36.0, 18.0, 28.0),
    'yellow': (86.0, -4.0, 68.0),
    'green': (54.0, -42.0, 26.0),
    # Measured on live frames: a royal-blue shirt sits at about (29, 20, -47),
    # because the camera renders blue cloth as blue-violet. Placing the blue
    # anchor at a=4 labelled those shirts purple; purple is kept for real
    # magenta-leaning garments (high a, b close to zero).
    'blue': (46.0, 14.0, -45.0),
    'purple': (38.0, 34.0, -18.0),
    'pink': (72.0, 34.0, 6.0),
}
_CHROMATIC_NAMES = tuple(n for n in _GARMENT_ANCHORS if n not in ('black', 'gray', 'white'))
_CHROMATIC_ANCHORS = np.array([_GARMENT_ANCHORS[n] for n in _CHROMATIC_NAMES], dtype=np.float32)


def illuminant_gains(image):
    """Per-channel gains that neutralise the scene's colour cast.

    The lobby's warm lighting pushed blue cloth towards purple/pink and tan
    towards purple, so the cast is estimated from the whole frame with
    shades-of-grey (Minkowski p=6), which ignores one dominant coloured
    object, then clamped so a genuinely blue scene is not bleached out.
    """
    if image is None or not getattr(image, 'size', 0):
        return None
    pixels = image.astype(np.float32)
    if pixels.ndim == 3:
        pixels = pixels.reshape(-1, 3)
    if len(pixels) > 60000:
        pixels = pixels[:: max(1, len(pixels) // 60000)]
    means = np.power(np.maximum((pixels ** 6).mean(axis=0), 1e-6), 1.0 / 6.0)
    gains = float(np.mean(means)) / np.maximum(means, 1e-3)
    return np.clip(gains, 0.85, 1.18).astype(np.float32)


def _apply_gains(crop, gains):
    if gains is None:
        return crop
    return np.clip(crop.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def dominant_garment_color(crop, gains=None):
    """Name the dominant garment colour of a body crop, or None if unusable.

    Works per pixel in LAB: skin is discarded (YCrCb test), coloured pixels
    vote for the nearest palette anchor weighted by their own chroma, and
    colourless pixels vote for black/grey/white by lightness. A near-black
    jacket therefore stays black instead of averaging into brown with the
    jeans below it, and a genuinely blue or brown garment still wins.
    """
    if crop is None or not getattr(crop, 'size', 0) or getattr(crop, 'ndim', 0) != 3:
        return None
    if min(crop.shape[0], crop.shape[1]) < 12:
        return None
    sample = _apply_gains(crop, gains)
    if sample.shape[0] * sample.shape[1] > 200 * 200:
        sample = cv2.resize(sample, (160, 160), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0] * (100.0 / 255.0)
    a_axis = lab[:, :, 1] - 128.0
    b_axis = lab[:, :, 2] - 128.0
    chroma = np.hypot(a_axis, b_axis)

    # Skin: YCrCb chroma range plus a saturation ceiling, because saturated
    # brown cloth falls inside the plain YCrCb box and used to be discarded
    # together with faces and hands.
    ycrcb = cv2.cvtColor(sample, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    skin = ((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)
            & (hsv[:, :, 1] >= 25) & (hsv[:, :, 1] <= 165) & (hsv[:, :, 2] >= 50))

    # A dark pixel needs real chroma to count as coloured; otherwise its hue is
    # sensor noise and the garment reads as black.
    chromatic = (chroma >= np.where(lightness < 32.0, 15.0, 11.0)) & ~skin
    colourless = ~chromatic & ~skin
    n_coloured = int(chromatic.sum())
    n_colourless = int(colourless.sum())

    if n_coloured < 24 or n_coloured < 0.12 * max(1, n_coloured + n_colourless):
        if n_colourless == 0:
            return None
        level = float(np.median(lightness[colourless]))
        if level < 38.0:
            return 'black'
        if level > 72.0:
            return 'white'
        return 'gray'

    points = np.stack([lightness[chromatic], a_axis[chromatic], b_axis[chromatic]], axis=1)
    distance = (((points[:, None, 0] - _CHROMATIC_ANCHORS[None, :, 0]) * 0.35) ** 2
                + (points[:, None, 1] - _CHROMATIC_ANCHORS[None, :, 1]) ** 2
                + (points[:, None, 2] - _CHROMATIC_ANCHORS[None, :, 2]) ** 2)
    nearest = distance.argmin(axis=1)
    weights = np.clip(np.hypot(points[:, 1], points[:, 2]), 6.0, 40.0)
    votes = np.bincount(nearest, weights=weights, minlength=len(_CHROMATIC_NAMES))
    winner = _CHROMATIC_NAMES[int(votes.argmax())]
    coloured_share = n_coloured / float(max(1, n_coloured + n_colourless))
    if coloured_share < 0.20:
        # The crop is mostly neutral: report the neutral garment rather than a
        # colour carried by a few stray pixels.
        level = float(np.median(lightness[~skin])) if (~skin).any() else float(np.median(lightness))
        if level < 38.0:
            return 'black'
        if level > 72.0:
            return 'white'
        return 'gray'
    # A dark, mostly colourless body is wearing black; a coloured garment needs
    # enough of the crop to be the honest answer.
    if coloured_share < 0.28 and float(np.median(lightness[chromatic])) < 38.0:
        return 'black'
    return winner


def clothing_color(frame, bbox):
    """Clothing colour of the upper garment, from the person's torso."""
    if frame is None or bbox is None or len(bbox) < 4:
        return {}
    x, y, w, h = [float(v) for v in bbox[:4]]
    if w <= 1.0 and h <= 1.0 and frame.shape[1] > 10 and frame.shape[0] > 10:
        fh, fw = frame.shape[:2]
        x, y, w, h = x * fw, y * fh, w * fw, h * fh
    x, y, w, h = int(x), int(y), int(w), int(h)
    if w <= 0 or h <= 0:
        return {}
    y1 = max(0, y + int(h * 0.18))
    y2 = min(frame.shape[0], y + int(h * 0.52))
    x1 = max(0, x + int(w * 0.20))
    x2 = min(frame.shape[1], x + int(w * 0.80))
    if y2 <= y1 or x2 <= x1:
        return {}
    # Extract person crop with context for balanced illuminant estimation
    px1 = max(0, x - int(w * 0.1))
    px2 = min(frame.shape[1], x + w + int(w * 0.1))
    py1 = max(0, y - int(h * 0.1))
    py2 = min(frame.shape[0], y + h + int(h * 0.1))
    person_crop = frame[py1:py2, px1:px2]
    torso_crop = frame[y1:y2, x1:x2]
    gains = illuminant_gains(person_crop) if person_crop.size else illuminant_gains(frame)
    color = dominant_garment_color(torso_crop, gains=gains)
    if not color:
        return {}
    return {'clothing_color': color, 'color_method': 'dominant garment colour (LAB palette)'}


def assign_results(results, objects):
    """Assign an observation once; overlapping people must not inherit each other's attributes."""
    assigned = {oid: {mid: [] for mid in (results or {})} for oid in objects}
    for mid, detections in (results or {}).items():
        is_sub_feature = mid in ('gender', 'face_detection', 'weapon', 'mask', 'ppe')
        thresh = 0.20 if is_sub_feature else 0.60
        for detection in detections:
            box = detection.get('bbox', [])
            if len(box) != 4:
                continue
            candidates = []
            x, y, w, h = box
            cx, cy = x + w / 2.0, y + h / 2.0
            for oid, obj in objects.items():
                if obj.get('disappeared'):
                    continue
                # Person-specific sub-features must not be assigned to vehicles
                if is_sub_feature and (obj.get('class_name') in ('car', 'truck', 'bus', 'motorcycle', 'bicycle', 'vehicle') or obj.get('object_type') == 'vehicle'):
                    continue
                rx, ry, rw, rh = obj['bbox']
                overlap = overlap_fraction(box, obj['bbox'])
                center_inside = (rx <= cx <= rx + rw) and (ry <= cy <= ry + rh)
                if overlap >= thresh or (is_sub_feature and center_inside):
                    distance = ((cx - rx - rw/2)/max(1, rw))**2 + ((cy - ry - rh/2)/max(1, rh))**2
                    candidates.append((distance, oid))
            if candidates:
                oid = min(candidates)[1]
                assigned[oid][mid].append(detection)
    return assigned
