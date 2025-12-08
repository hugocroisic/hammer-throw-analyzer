import mediapipe as mp
import cv2
import math

class PoseDetector:
    def __init__(self, complexity=2):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False, 
            model_complexity=complexity,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = mp.solutions.drawing_utils

    def process_frame(self, frame):
        """Convertit l'image et détecte le squelette."""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)
        return results, image_rgb

    def get_hand_center(self, results):
        """Calcule la position (x, y) du centre des mains (normalisée 0.0-1.0)."""
        if not results.pose_landmarks:
            return None
        
        landmarks = results.pose_landmarks.landmark
        wrist_l = landmarks[15] # Poignet gauche
        wrist_r = landmarks[16] # Poignet droit
        
        center_x = (wrist_l.x + wrist_r.x) / 2
        center_y = (wrist_l.y + wrist_r.y) / 2
        
        return center_x, center_y

    def draw_landmarks(self, image, results):
        """Dessine le squelette sur l'image."""
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                image, 
                results.pose_landmarks, 
                self.mp_pose.POSE_CONNECTIONS
            )