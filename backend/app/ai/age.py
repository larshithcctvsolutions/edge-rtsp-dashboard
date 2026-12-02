"""Optional ONNX age estimates on detected faces; not a verified age or identity."""
import cv2
import numpy as np
from PIL import Image
from app.core.config import PROJECT_ROOT

class AgeEstimator:
    def __init__(self, path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.detector = cv2.FaceDetectorYN.create(
            str(PROJECT_ROOT / 'weights/face-detection/yunet.onnx'), '', (640, 640), .9,
        )

    def detect(self, frame):
        self.last_skip_reason = None
        scale = min(1., 640/max(frame.shape[:2]))
        image = cv2.resize(frame, None, fx=scale, fy=scale)
        self.detector.setInputSize((image.shape[1],image.shape[0]))
        _, faces = self.detector.detect(image)
        if faces is None:
            self.last_skip_reason = "No clear face in the person crop"
            return []
        if len(faces) != 1:
            self.last_skip_reason = "Multiple faces in the person crop"
            return []
        face = faces[0]
        x,y,w,h = [int(v/scale) for v in face[:4]]
        eye_span = abs(float(face[6] - face[4]))
        eye_center = float(face[4] + face[6]) / 2
        if min(w,h) < 64:
            self.last_skip_reason = "Face too small"
            return []
        if eye_span < float(face[2]) * .25 or abs(float(face[8]) - eye_center) > eye_span * .22:
            self.last_skip_reason = "Face angle too oblique"
            return []
        crop = frame[max(0,y):min(frame.shape[0],y+h),max(0,x):min(frame.shape[1],x+w)]
        if not crop.size:
            self.last_skip_reason = "Face cropped out of the image"
            return []
        if cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < 35:
            self.last_skip_reason = "Face too blurry"
            return []
        rgb = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).resize((224,224), Image.Resampling.BILINEAR)
        array = np.asarray(rgb, dtype=np.float32)/255.
        array = (array-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        output = self.session.run(None, {self.input_name:array.transpose(2,0,1)[None]})[0].reshape(-1)
        age = float(output[0])
        if not np.isfinite(age):
            return []
        age = round(max(0,min(100,age)))
        lower = min(90, age//10*10)
        age_band = f'{lower}-{100 if lower == 90 else lower+9}'
        return [{'class_name':f'estimated age {age_band}', 'estimated_age':age, 'age_band':age_band,
                 'confidence':float(face[-1]), 'confidence_kind':'face_detection',
                 'bbox':[x,y,w,h], 'model_id':'age_estimation'}]
