import cv2
import numpy as np


class FaceWhitener:
    def __init__(self):
        self.whitening_intensity = 0.5
    
    def set_intensity(self, intensity):
        self.whitening_intensity = max(0.0, min(1.0, intensity))
    
    def skin_whitening(self, image, face_rect=None):
        if face_rect is not None:
            x, y, w, h = face_rect
            result = image.copy()
            face_region = result[y:y+h, x:x+w]
            whitened_face = self._apply_whitening(face_region)
            result[y:y+h, x:x+w] = whitened_face
            return result
        else:
            return self._apply_whitening(image)
    
    def _apply_whitening(self, image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        
        l_whitened = cv2.addWeighted(
            l, 1 - self.whitening_intensity,
            l_clahe, self.whitening_intensity,
            0
        )
        
        l_whitened = np.clip(l_whitened * (1 + self.whitening_intensity * 0.3), 0, 255).astype(np.uint8)
        
        lab_whitened = cv2.merge([l_whitened, a, b])
        result = cv2.cvtColor(lab_whitened, cv2.COLOR_LAB2BGR)
        
        result = self._smooth_skin(result)
        
        return result
    
    def _smooth_skin(self, image):
        bilateral = cv2.bilateralFilter(image, 9, 75, 75)
        
        intensity = 0.3 * self.whitening_intensity
        result = cv2.addWeighted(image, 1 - intensity, bilateral, intensity, 0)
        
        return result
    
    def auto_whitening(self, image, face_detector):
        faces = face_detector.detect_faces(image)
        
        if len(faces) == 0:
            return image, []
        
        result = image.copy()
        for face in faces:
            result = self.skin_whitening(result, face)
        
        return result, faces
    
    def detect_and_whiten(self, image, face_detector, draw_faces=True):
        result, faces = self.auto_whitening(image, face_detector)
        
        if draw_faces and len(faces) > 0:
            result = face_detector.draw_faces(result, faces)
        
        return result, faces
