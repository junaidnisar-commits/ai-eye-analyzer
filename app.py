import os
import cv2
import numpy as np
import base64
import anthropic
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
client = None  # initialized after API key is set


def get_client():
    global client
    if client is None:
        key = os.environ.get('ANTHROPIC_API_KEY', '')
        if key:
            client = anthropic.Anthropic(api_key=key)
    return client


@app.route('/set_api_key', methods=['POST'])
def set_api_key():
    global client
    key = request.json.get('api_key', '').strip()
    if not key:
        return jsonify({'success': False, 'error': 'No API key provided'})
    try:
        # Quick validation — create client and make a minimal call
        test_client = anthropic.Anthropic(api_key=key)
        test_client.models.list()
        client = test_client
        os.environ['ANTHROPIC_API_KEY'] = key
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def decode_image(data_url: str) -> np.ndarray:
    _, data = data_url.split(',', 1) if ',' in data_url else ('', data_url)
    img_bytes = base64.b64decode(data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def strip_header(data_url: str) -> str:
    return data_url.split(',', 1)[1] if ',' in data_url else data_url


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze_frame', methods=['POST'])
def analyze_frame():
    frame_data = request.json.get('frame', '')
    if not frame_data:
        return jsonify({'status': 'error', 'message': 'No frame received'})

    frame = decode_image(frame_data)
    if frame is None:
        return jsonify({'status': 'error', 'message': 'Could not decode frame'})

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    # Try face detection — lenient params so close-up faces still register
    faces = face_cascade.detectMultiScale(gray_eq, scaleFactor=1.2, minNeighbors=3, minSize=(40, 40))

    overlay = []

    if len(faces) > 0:
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        overlay.append({'type': 'face', 'x': int(fx), 'y': int(fy), 'w': int(fw), 'h': int(fh)})
        roi_gray = gray[fy:fy+fh, fx:fx+fw]
        roi_eq   = cv2.equalizeHist(roi_gray)
        raw_eyes = eye_cascade.detectMultiScale(roi_eq, scaleFactor=1.1, minNeighbors=6, minSize=(12, 12))
        # Convert to full-frame coords
        all_eyes = [(fx+ex, fy+ey, ew, eh) for (ex, ey, ew, eh) in raw_eyes]
    else:
        # Fallback: scan full frame directly (handles extreme close-up where face bbox fails)
        raw_eyes = eye_cascade.detectMultiScale(gray_eq, scaleFactor=1.1, minNeighbors=8, minSize=(20, 20))
        all_eyes = [(ex, ey, ew, eh) for (ex, ey, ew, eh) in raw_eyes]

    # Keep only the 2 largest eyes — eliminates false positives like nostrils/shadows
    all_eyes = sorted(all_eyes, key=lambda e: e[2]*e[3], reverse=True)[:2]
    # Sort left→right for consistent labeling
    all_eyes = sorted(all_eyes, key=lambda e: e[0])

    eye_rects = [{'x': int(ex), 'y': int(ey), 'w': int(ew), 'h': int(eh)} for (ex, ey, ew, eh) in all_eyes]
    for r in eye_rects:
        overlay.append({'type': 'eye', **r})

    if len(all_eyes) == 0:
        return jsonify({
            'status': 'no_eyes',
            'message': 'No eyes detected — face the camera and open your eyes fully.',
            'ready': False, 'progress': 0, 'overlay': overlay, 'eye_rects': [],
            'num_eyes': 0, 'eye_sharp': 0,
            'frame_size': {'w': w, 'h': h}
        })

    # Sharpness on the best eye's pixel region
    bx, by, bw, bh = max(all_eyes, key=lambda e: e[2]*e[3])
    eye_roi   = gray[by:by+bh, bx:bx+bw]
    eye_sharp = sharpness(eye_roi) if eye_roi.size > 0 else 0

    avg_eye_pct = sum(e[2]*e[3] for e in all_eyes) / len(all_eyes) / (w * h) * 100
    num_eyes    = len(all_eyes)

    if num_eyes < 2:
        if avg_eye_pct < 0.5:
            status, msg, prog = 'too_far',  '⬆  Move closer — need both eyes in frame',      int(avg_eye_pct/0.5*35)
        else:
            status, msg, prog = 'one_eye',  '↔  Adjust angle — need both eyes visible',      45
    elif avg_eye_pct < 0.5:
        status, msg, prog = 'too_far',      '⬆  Move closer to the camera',                  int(avg_eye_pct/1.2*55)
    elif avg_eye_pct < 0.9:
        status, msg, prog = 'closer',       '⬆  A bit closer…',                              55 + int((avg_eye_pct-0.5)/0.4*20)
    elif avg_eye_pct < 1.2:
        status, msg, prog = 'almost',       '⬆  Almost there',                               75 + int((avg_eye_pct-0.9)/0.3*15)
    elif eye_sharp < 15:
        # Very blurry — warn but still allow capture if user clicks manually
        status, msg, prog = 'blurry',       '⚠  Hold very still',                            88
    else:
        status, msg, prog = 'ready',        '✓  Both eyes detected — hold still!',           100

    return jsonify({
        'status': status,
        'message': msg,
        'ready': status in ('ready', 'blurry'),   # allow capture even if slightly blurry
        'progress': min(prog, 100),
        'avg_eye_pct': round(avg_eye_pct, 2),
        'eye_sharp': round(eye_sharp, 1),
        'num_eyes': num_eyes,
        'overlay': overlay,
        'eye_rects': eye_rects,
        'frame_size': {'w': w, 'h': h}
    })


@app.route('/analyze_eyes', methods=['POST'])
def analyze_eyes():
    data = request.json
    main_frame  = data.get('main')
    left_crop   = data.get('left_crop')
    right_crop  = data.get('right_crop')
    vid_frames  = data.get('frames', [])

    def img_block(data_url):
        return {
            'type': 'image',
            'source': {'type': 'base64', 'media_type': 'image/jpeg', 'data': strip_header(data_url)}
        }

    content = [{
        'type': 'text',
        'text': (
            "You are an expert ophthalmologist and optometrist conducting a remote eye screening. "
            "You have been given close-up webcam images of a patient's eyes captured simultaneously. "
            "The images are from a front-facing (selfie) camera so they are mirror-flipped — "
            "the eye on the LEFT side of the image is the patient's RIGHT eye, and vice versa.\n\n"
            "**EXAMINE each eye for:**\n"
            "1. **Cornea** — clarity, transparency, surface irregularities, opacities\n"
            "2. **Sclera** — color (yellowing, redness), visible vessel prominence\n"
            "3. **Conjunctiva** — conjunctivitis, dryness, irritation\n"
            "4. **Iris** — structure, color, uniformity, any abnormalities\n"
            "5. **Pupil** — shape, apparent size, symmetry between eyes\n"
            "6. **Limbus** — cornea-sclera border clarity\n"
            "7. **Eyelids & Periorbital** — ptosis, blepharitis, swelling\n"
            "8. **Lens clarity** — any early cataract signs if visible\n"
            "9. **Vascularization** — conjunctival injection patterns\n\n"
            "**REFRACTIVE ERROR INDICATORS:**\n"
            "- Corneal irregularities, structural asymmetry between the two eyes\n"
            "- Signs of habitual squinting in periorbital tissues\n\n"
            "**PROVIDE A STRUCTURED REPORT:**\n"
            "- Right Eye findings (left side of image)\n"
            "- Left Eye findings (right side of image)\n"
            "- Bilateral comparative analysis\n"
            "- Health concerns rated: None / Monitor / See Doctor / Urgent\n"
            "- **Glasses Recommendation**: clear yes/no with reasoning\n"
            "- Eye Health Score per eye (1–10)\n"
            "- Recommended next steps\n\n"
            "⚠️ End with a disclaimer that this is an AI screening tool, not a substitute for professional examination."
        )
    }]

    if main_frame:
        content.append({'type': 'text', 'text': '\n## Full Face — Both Eyes Together'})
        content.append(img_block(main_frame))

    if left_crop:
        content.append({'type': 'text', 'text': '\n## Right Eye Close-up (left side of frame)'})
        content.append(img_block(left_crop))

    if right_crop:
        content.append({'type': 'text', 'text': '\n## Left Eye Close-up (right side of frame)'})
        content.append(img_block(right_crop))

    for i, f in enumerate(vid_frames[:1]):
        if f:
            content.append({'type': 'text', 'text': f'*Video frame {i+1} — motion/blink reference*'})
            content.append(img_block(f))

    content.append({'type': 'text', 'text': '\nPlease provide your comprehensive ophthalmological assessment now.'})

    try:
        c = get_client()
        if not c:
            return jsonify({'success': False, 'error': 'API key not set'})
        response = c.messages.create(
            model='claude-sonnet-4-6',
            max_tokens=1500,
            messages=[{'role': 'user', 'content': content}]
        )
        return jsonify({'success': True, 'analysis': response.content[0].text})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5001)
