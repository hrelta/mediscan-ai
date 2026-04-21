import cv2
import numpy as np
import mediapipe as mp
import logging

logger = logging.getLogger(__name__)

mp_face_detection = mp.solutions.face_detection
mp_drawing        = mp.solutions.drawing_utils

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

logger.info("MediaPipe Face Detection & Face Mesh initialized.")


def detect_face(frame):
    """
    Deteksi wajah pada frame menggunakan MediaPipe Face Detection.

    Args:
        frame (np.ndarray): BGR image dari OpenCV

    Returns:
        dict:
            detected    (bool)  – apakah wajah terdeteksi
            confidence  (float) – skor keyakinan 0.0–1.0
            bbox        (dict)  – {x, y, w, h} dalam piksel, atau None
            landmarks   (dict)  – titik-titik wajah utama, atau None
            annotated_frame (np.ndarray) – frame dengan bounding box tergambar
    """

    result = {
        'detected':   False,
        'confidence': 0.0,
        'bbox':       None,
        'landmarks':  None,
        'annotated_frame': frame.copy()
    }

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = frame.shape[:2]

    detection_results = face_detector.process(rgb_frame)

    if not detection_results.detections:
        return result  # Tidak ada wajah terdeteksi

    best = max(
        detection_results.detections,
        key=lambda d: d.score[0]
    )

    confidence = float(best.score[0])

    bb = best.location_data.relative_bounding_box

    x = max(0, int(bb.xmin * w))
    y = max(0, int(bb.ymin * h))
    bw = min(int(bb.width  * w), w - x)
    bh = min(int(bb.height * h), h - y)

    kp = best.location_data.relative_keypoints
    landmarks = {
        'right_eye':  (int(kp[0].x * w), int(kp[0].y * h)),
        'left_eye':   (int(kp[1].x * w), int(kp[1].y * h)),
        'nose_tip':   (int(kp[2].x * w), int(kp[2].y * h)),
        'mouth':      (int(kp[3].x * w), int(kp[3].y * h)),
    }

    annotated = frame.copy()
    _draw_face_box(annotated, x, y, bw, bh, confidence)
    _draw_landmarks(annotated, landmarks)

    result.update({
        'detected':   True,
        'confidence': round(confidence, 4),
        'bbox':       {'x': x, 'y': y, 'w': bw, 'h': bh},
        'landmarks':  landmarks,
        'annotated_frame': annotated
    })

    return result


def _draw_face_box(frame, x, y, w, h, confidence):
    """Gambar bounding box neon-hijau + corner brackets di frame.
    Confidence score TIDAK digambar di canvas karena canvas di-mirror CSS,
    teks akan terbalik. Score ditampilkan di status panel HTML."""

    color     = (0, 255, 65)   # Neon green BGR
    thickness = 2

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

    bracket_len = min(w, h) // 6
    pts = [
        [(x, y + bracket_len), (x, y), (x + bracket_len, y)],
        [(x + w - bracket_len, y), (x + w, y), (x + w, y + bracket_len)],
        [(x, y + h - bracket_len), (x, y + h), (x + bracket_len, y + h)],
        [(x + w - bracket_len, y + h), (x + w, y + h), (x + w, y + h - bracket_len)],
    ]
    for poly in pts:
        for i in range(len(poly) - 1):
            cv2.line(frame, poly[i], poly[i + 1], color, thickness + 1)


def _draw_landmarks(frame, landmarks):
    """Gambar titik-titik landmark wajah (mata, hidung, mulut)."""
    for name, (lx, ly) in landmarks.items():
        cv2.circle(frame, (lx, ly), 3, (0, 200, 255), -1)


RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD_DROWSY    = 0.22   
EAR_THRESHOLD_VERY_DROWSY = 0.17 

DROWSY_FRAME_COUNT = 3
_drowsy_counter = 0


def _calculate_ear(eye_landmarks):
    """
    Hitung Eye Aspect Ratio (EAR) dari 6 titik landmark mata.

    Formula EAR:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    Titik p1–p6 mengikuti urutan landmark MediaPipe:
        p1 = sudut luar mata (horizontal kiri)
        p2 = titik atas-luar
        p3 = titik atas-dalam
        p4 = sudut dalam mata (horizontal kanan)
        p5 = titik bawah-dalam
        p6 = titik bawah-luar

    Args:
        eye_landmarks (list): list of (x, y) tuples, 6 titik

    Returns:
        float: nilai EAR
    """
    A = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
    B = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
    C = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))

    if C == 0:
        return 0.0

    ear = (A + B) / (2.0 * C)
    return round(float(ear), 4)


def detect_fatigue(frame, face_result):
    """
    Deteksi tingkat kelelahan/kantuk berdasarkan Eye Aspect Ratio (EAR).

    Menggunakan MediaPipe Face Mesh untuk mendapatkan 468 landmark wajah,
    kemudian menghitung EAR dari titik-titik landmark di sekitar mata.

    Args:
        frame       (np.ndarray): BGR image dari OpenCV
        face_result (dict)      : hasil dari detect_face()

    Returns:
        dict:
            level     (str)        – 'Normal' | 'Drowsy' | 'Very Drowsy'
            ear_score (float|None) – rata-rata EAR kedua mata
            left_ear  (float)      – EAR mata kiri
            right_ear (float)      – EAR mata kanan
    """

    global _drowsy_counter

    default = {
        'level':     'Unknown',
        'ear_score': None,
        'left_ear':  None,
        'right_ear': None,
    }

    if not face_result.get('detected'):
        _drowsy_counter = 0
        return default

    try:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        mesh_results = face_mesh.process(rgb_frame)

        if not mesh_results.multi_face_landmarks:
            return default

        face_landmarks = mesh_results.multi_face_landmarks[0]

        lm = face_landmarks.landmark  # list of 468 normalized landmarks

        def get_point(idx):
            """Konversi landmark relatif → piksel."""
            return (int(lm[idx].x * w), int(lm[idx].y * h))

        right_eye_pts = [get_point(i) for i in RIGHT_EYE_IDX]
        left_eye_pts  = [get_point(i) for i in LEFT_EYE_IDX]

        right_ear = _calculate_ear(right_eye_pts)
        left_ear  = _calculate_ear(left_eye_pts)

        avg_ear = round((right_ear + left_ear) / 2.0, 4)

        if avg_ear < EAR_THRESHOLD_DROWSY:
            _drowsy_counter += 1
        else:
            _drowsy_counter = max(0, _drowsy_counter - 1)

        if _drowsy_counter >= DROWSY_FRAME_COUNT:
            if avg_ear < EAR_THRESHOLD_VERY_DROWSY:
                level = 'Very Drowsy'
            else:
                level = 'Drowsy'
        else:
            level = 'Normal'

        return {
            'level':     level,
            'ear_score': avg_ear,
            'left_ear':  left_ear,
            'right_ear': right_ear,
        }

    except Exception as e:
        logger.warning(f"Fatigue detection error: {e}")
        return default

_fer_detector = None

def _get_fer():
    """Inisialisasi FER detector sekali saja (lazy init)."""
    global _fer_detector
    if _fer_detector is None:
        try:
            from fer import FER
            _fer_detector = FER(mtcnn=False)
            logger.info("FER emotion detector initialized.")
        except Exception as e:
            logger.warning(f"FER not available: {e}")
            _fer_detector = False
    return _fer_detector if _fer_detector else None


def detect_emotion(frame, face_result):
    """Deteksi emosi wajah menggunakan FER library."""

    default = {'label': 'Unknown', 'confidence': 0.0, 'all_scores': {}}

    if not face_result.get('detected'):
        return default

    fer = _get_fer()
    if fer is None:
        return default

    try:
        h, w = frame.shape[:2]
        scale = min(1.0, 480 / w)
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame.copy()

        emotions = fer.detect_emotions(small)

        if not emotions:
            return default

        scores     = emotions[0]['emotions']
        dominant   = max(scores, key=scores.get)
        confidence = round(scores[dominant] * 100, 1)

        return {
            'label':      dominant.capitalize(),
            'confidence': confidence,
            'all_scores': {k: round(v * 100, 1) for k, v in scores.items()}
        }

    except Exception as e:
        logger.warning(f"Emotion detection error: {e}")
        return default


NOSE_MOUTH_REGION = [
    1, 2, 3, 4, 5, 6, 19, 20, 94, 125, 141, 235,
    164, 165, 166, 167, 168,
    11, 12, 13, 14, 15, 16, 17, 18,
    61, 62, 63, 185, 40, 39, 37,
    267, 269, 270, 291, 292, 308,
    175, 176, 148, 152, 377, 400,
]


def detect_mask(frame, face_result):
    """
    Deteksi apakah user memakai masker wajah.

    Cara kerja:
    1. Ambil landmark Face Mesh di area hidung-mulut
    2. Crop region tersebut dari frame
    3. Analisis warna & variance piksel:
       - Masker biasanya memiliki warna uniform (putih/biru/hijau)
         dan variance rendah → masker terdeteksi
       - Kulit wajah memiliki tekstur dan variance lebih tinggi

    Args:
        frame       (np.ndarray): BGR image dari OpenCV
        face_result (dict)      : hasil dari detect_face()

    Returns:
        dict:
            detected (bool) – True jika masker terdeteksi
            label    (str)  – 'Mask' | 'No Mask'
            confidence (float) – skor keyakinan 0–100
    """

    default = {'detected': False, 'label': 'No Mask', 'confidence': 0.0}

    if not face_result.get('detected'):
        return default

    bbox = face_result.get('bbox')
    if not bbox:
        return default

    try:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        mesh_results = face_mesh.process(rgb_frame)
        if not mesh_results.multi_face_landmarks:
            return default

        lm = mesh_results.multi_face_landmarks[0].landmark

        pts = []
        for idx in NOSE_MOUTH_REGION:
            x_px = int(lm[idx].x * w)
            y_px = int(lm[idx].y * h)
            # Pastikan dalam batas frame
            x_px = max(0, min(w - 1, x_px))
            y_px = max(0, min(h - 1, y_px))
            pts.append((x_px, y_px))

        if not pts:
            return default

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        rx1, rx2 = max(0, min(xs) - 10), min(w, max(xs) + 10)
        ry1, ry2 = max(0, min(ys) - 10), min(h, max(ys) + 10)

        if rx2 <= rx1 or ry2 <= ry1:
            return default

        region = frame[ry1:ry2, rx1:rx2]
        if region.size == 0:
            return default

        hsv_region = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

        mean_sat   = float(np.mean(hsv_region[:, :, 1]))   # Saturation
        mean_val   = float(np.mean(hsv_region[:, :, 2]))   # Value (brightness)
        variance   = float(np.var(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)))
        mean_bgr   = np.mean(region, axis=(0, 1))           # [B, G, R]

        mask_score = 0.0

        if mean_sat < 80 and mean_val > 150:
            mask_score += 50.0
        elif mean_sat < 120 and mean_val > 170:
            mask_score += 35.0
        elif mean_sat < 60:
            mask_score += 25.0

        if variance < 1500:
            mask_score += 30.0
        elif variance < 3000:
            mask_score += 15.0

        if mean_bgr[0] > mean_bgr[2] + 15 and mean_bgr[0] > mean_bgr[1] + 5:
            mask_score += 20.0

        if mean_bgr[1] > mean_bgr[2] + 15 and mean_bgr[1] > mean_bgr[0]:
            mask_score += 15.0

        if mean_val < 80 and mean_sat < 80:
            mask_score += 30.0

        mask_score = min(mask_score, 100.0)

        is_mask = mask_score >= 40.0

        return {
            'detected':   is_mask,
            'label':      'Mask' if is_mask else 'No Mask',
            'confidence': round(mask_score, 1),
        }

    except Exception as e:
        logger.warning(f"Mask detection error: {e}")
        return default