import cv2
import numpy as np


class FaceDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.smile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )
    
    def detect_faces(self, image, min_neighbors=5, min_size=(30, 30)):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        return faces
    
    def detect_eyes(self, image, face_rect):
        x, y, w, h = face_rect
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        roi_gray = gray[y:y+h, x:x+w]
        eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.1, 5)
        return eyes
    
    def detect_smile(self, image, face_rect):
        x, y, w, h = face_rect
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        roi_gray = gray[y:y+h, x:x+w]
        smiles = self.smile_cascade.detectMultiScale(roi_gray, 1.7, 22)
        return len(smiles) > 0
    
    def draw_faces(self, image, faces, color=(255, 0, 0), thickness=2):
        result = image.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(result, (x, y), (x+w, y+h), color, thickness)
        return result
    
    def get_face_regions(self, image, faces):
        face_regions = []
        for (x, y, w, h) in faces:
            face_regions.append(image[y:y+h, x:x+w])
        return face_regions
