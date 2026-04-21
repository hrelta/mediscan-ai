from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import base64
import numpy as np
import cv2
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)
app.config['SECRET_KEY'] = 'mediscan-ai-secret-key-2025'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB upload

try:
    from detection_modules import (
        detect_face,
        detect_fatigue,
        detect_mask,
        detect_emotion
    )
    MODULES_LOADED = True
    logger.info("Detection modules loaded successfully")
except ImportError as e:
    MODULES_LOADED = False
    logger.warning(f"Detection modules not yet available: {e}")


@app.route('/')
def index():
    """Render the main dashboard page."""
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health_check():
    """Simple health check endpoint to verify server is running."""
    return jsonify({
        'status': 'ok',
        'message': 'MediScan AI server is running',
        'modules_loaded': MODULES_LOADED
    })


@app.route('/api/analyze', methods=['POST'])
def analyze_frame():
    """
    Receive a base64-encoded image frame from the browser,
    run all detection modules, and return the results as JSON.
    """
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data received'}), 400

        image_data = data['image']
        # Remove the data:image/jpeg;base64, prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)
        np_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'error': 'Failed to decode image'}), 400

        results = {
            'face': {'detected': False, 'confidence': 0.0, 'bbox': None},
            'fatigue': {'level': 'Unknown', 'ear_score': None},
            'emotion': {'label': 'Unknown', 'confidence': 0.0},
            'mask': {'detected': False, 'label': 'Unknown'},
            'annotated_image': None
        }

        if MODULES_LOADED:
            face_result = detect_face(frame)

            annotated_frame = face_result.pop('annotated_frame', None)

            results['face'] = face_result

            if face_result.get('detected'):
                results['fatigue'] = detect_fatigue(frame, face_result)
                results['emotion'] = detect_emotion(frame, face_result)
                results['mask']    = detect_mask(frame, face_result)

            if annotated_frame is not None:
                _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                results['annotated_image'] = (
                    'data:image/jpeg;base64,' + base64.b64encode(buffer).decode('utf-8')
                )

        return jsonify(results)

    except Exception as e:
        logger.error(f"Error during frame analysis: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    logger.info("Starting MediScan AI server on http://127.0.0.1:5000")
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )