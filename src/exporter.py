import cv2
import numpy as np

class VideoExporter:
    def __init__(self, output_path, fps, video_dims):
        """
        Initialise l'enregistrement vidéo.
        video_dims: tuple (largeur_source, hauteur_source)
        """
        self.video_w, self.video_h = video_dims
        
        self.graph_w = 600
        
        self.total_w = self.graph_w + self.video_w 
        self.total_h = max(self.video_h, 600)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (self.total_w, self.total_h))
        
        print(f"🎥 Exportateur prêt : {self.total_w}x{self.total_h} px @ {fps} FPS")

    def write_frame(self, video_frame, graph_image):
        """Assemble l'image vidéo et l'image du graphique côte à côte."""
        # Création du fond vide noir
        canvas = np.zeros((self.total_h, self.total_w, 3)) + 240
        canvas = canvas.astype(np.uint8)
        
        # A. Coller la vidéo à GAUCHE (centrée verticalement)
        y_offset = (self.total_h - self.video_h) // 2
        canvas[y_offset:y_offset+self.video_h, 0:self.video_w] = video_frame
        
        # B. Coller le graphique à DROITE
        if graph_image is not None:
            # On redimensionne l'image du graph pour qu'elle rentre pile dans la zone
            graph_resized = cv2.resize(graph_image, (self.graph_w, self.total_h))
            
            # On colle
            canvas[:, self.video_w:] = graph_resized

        # Écriture dans le fichier
        self.writer.write(canvas)

    def release(self):
        self.writer.release()