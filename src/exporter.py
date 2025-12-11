import cv2
import numpy as np

class VideoExporter:
    def __init__(self, output_path, fps, video_dims):
        """
        Gère l'enregistrement de la vidéo de sortie.
        """
        self.source_w, self.source_h = video_dims
        
        # --- MODIFICATION QUALITÉ ---
        # Avant c'était 800, c'est trop petit. On passe à 1280 (HD) ou on garde l'original.
        # Si ta vidéo source est 1080p, mettre 1280 est un bon compromis poids/qualité.
        self.display_vid_w = 1280 
        
        # On garde le ratio d'aspect original
        ratio = self.display_vid_w / self.source_w
        self.display_vid_h = int(self.source_h * ratio)
        
        # On agrandit aussi la zone du graphique pour que ce soit net
        self.graph_w = 800 
        
        # Calcul de la taille totale du canvas
        self.total_w = self.graph_w + self.display_vid_w 
        self.total_h = max(self.display_vid_h, 800) # Hauteur min pour le graph
        
        # --- MODIFICATION CODEC ---
        # 'mp4v' compresse trop et fait des carrés moches.
        # 'avc1' (H.264) est bien meilleur. Si ça plante, remets 'mp4v'.
        try:
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
        except:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (self.total_w, self.total_h))
        
        print(f"🎥 Exportateur HD prêt : {self.total_w}x{self.total_h} px")

    def write_frame(self, video_frame, graph_image):
        # 1. On redimensionne l'image vidéo proprement (INTER_AREA est mieux pour réduire)
        video_resized = cv2.resize(video_frame, (self.display_vid_w, self.display_vid_h), interpolation=cv2.INTER_AREA)
        
        h_vid, w_vid, _ = video_resized.shape
        
        # 2. Fond blanc cassé (c'est plus joli que gris moche)
        canvas = (np.zeros((self.total_h, self.total_w, 3)) + 250).astype(np.uint8)
        
        # 3. Collage Vidéo (Centré verticalement)
        y_offset_vid = (self.total_h - h_vid) // 2
        if y_offset_vid < 0: y_offset_vid = 0
        
        canvas[y_offset_vid:y_offset_vid+h_vid, 0:w_vid] = video_resized
        
        # 4. Collage Graphique
        if graph_image is not None:
            target_graph_w = self.graph_w 
            target_graph_h = self.total_h
            
            # INTER_CUBIC est mieux pour le texte des graphes
            graph_resized = cv2.resize(graph_image, (target_graph_w, target_graph_h), interpolation=cv2.INTER_CUBIC)
            
            canvas[:, self.display_vid_w:] = graph_resized

        self.writer.write(canvas)

    def release(self):
        self.writer.release()