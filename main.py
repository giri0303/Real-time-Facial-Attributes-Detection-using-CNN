import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------------- CONFIG ------------------------
FACE_PROTO = "deploy.prototxt"
FACE_MODEL = "res10_300x300_ssd_iter_140000_fp16.caffemodel"

AGE_PROTO = "age_deploy.prototxt"
AGE_MODEL = "age_net.caffemodel"

GENDER_PROTO = "gender_deploy.prototxt"
GENDER_MODEL = "gender_net.caffemodel"

EMOTION_MODEL = "emotion_model.hdf5"

FRAME_WIDTH = 640
FRAME_HEIGHT = 480
PADDING = 10

# ---------------------- LABELS ------------------------
AGE_LIST = ['(5-7)', '(7-15)', '(16-21)', '(21-25)',
            '(25-29)', '(30-39)', '(40-50)', '(51-75)']

GENDER_LIST = ['Male', 'Female']

EMOTION_LIST = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# ---------------------- LOAD MODELS ------------------------
faceNet = cv2.dnn.readNet(FACE_MODEL, FACE_PROTO)
ageNet = cv2.dnn.readNet(AGE_MODEL, AGE_PROTO)
genderNet = cv2.dnn.readNet(GENDER_MODEL, GENDER_PROTO)

emotionNet = load_model(EMOTION_MODEL, compile=False)

for net in (faceNet, ageNet, genderNet):
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# auto detect emotion input size
emotion_h, emotion_w = emotionNet.input_shape[1:3]

# -------- EMOTION SMOOTHING --------
emotion_buffer = []
BUFFER_SIZE = 10

# ---------------------- FACE DETECTION ------------------------
def get_face_boxes(net, frame, threshold=0.7):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300), (104, 117, 123), swapRB=False
    )
    net.setInput(blob)
    detections = net.forward()
    boxes = []

    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > threshold:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            boxes.append((x1, y1, x2, y2, conf))
    return boxes

# ---------------------- VIDEO STREAM ------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    boxes = get_face_boxes(faceNet, frame)

    for x1, y1, x2, y2, conf in boxes:
        x1p = max(0, x1 - PADDING)
        y1p = max(0, y1 - PADDING)
        x2p = min(frame.shape[1], x2 + PADDING)
        y2p = min(frame.shape[0], y2 + PADDING)

        face = frame[y1p:y2p, x1p:x2p]
        if face.size == 0:
            continue

        # normalize face size (improves emotion accuracy)
        face = cv2.resize(face, (256, 256))

        # -------- AGE & GENDER --------
        face_blob = cv2.dnn.blobFromImage(
            face, 1.0, (227, 227),
            MODEL_MEAN_VALUES, swapRB=False
        )

        genderNet.setInput(face_blob)
        gender_preds = genderNet.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]

        ageNet.setInput(face_blob)
        age_preds = ageNet.forward()
        age = AGE_LIST[age_preds[0].argmax()]

        # -------- EMOTION PREPROCESSING (HIGH ACCURACY) --------
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (5,5), 0)

        resized = cv2.resize(gray, (emotion_w, emotion_h))
        normalized = resized / 255.0
        reshaped = normalized.reshape(1, emotion_h, emotion_w, 1)

        emotion_preds = emotionNet.predict(reshaped, verbose=0)

        # smoothing
        emotion_buffer.append(emotion_preds)
        if len(emotion_buffer) > BUFFER_SIZE:
            emotion_buffer.pop(0)

        avg_preds = np.mean(emotion_buffer, axis=0)
        emotion = EMOTION_LIST[np.argmax(avg_preds)]

        # confidence filtering
        confidence = np.max(avg_preds)
        if confidence < 0.30:
            emotion = "Neutral"

        # -------- DRAW --------
        label = f"{gender}, {age}, {emotion}"

        cv2.rectangle(frame, (x1p, y1p), (x2p, y2p), (255, 0, 0), 2)

        cv2.putText(frame, label,
                    (x1p, y1p - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2)

        cv2.putText(frame,
                    f"Conf: {conf:.2f}",
                    (x1p, y2p + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1)

    cv2.imshow("High Accuracy Facial Attribute Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()