def calculate_conversion_factor(all_landmarks_history, real_height_m=1.70):
    """
    Parcourt l'historique pour trouver la hauteur maximale (en pixels normalisés)
    de l'athlète et en déduit le facteur de conversion Mètres/Pixels.
    """
    max_height_norm = 0
    
    for landmarks in all_landmarks_history:
        if not landmarks: 
            continue
            
        # Récupération des points (Y est normalisé de 0 à 1)
        # Point 0 = Nez
        y_nose = landmarks[0].y
        
        # Points 29 & 30 = Talons (Gauche/Droit). On prend le plus bas (max Y)
        y_heel_l = landmarks[29].y
        y_heel_r = landmarks[30].y
        y_heel = max(y_heel_l, y_heel_r)
        
        # Hauteur instantanée (valeur absolue)
        current_height = abs(y_heel - y_nose)
        
        # On garde le max (quand elle est debout)
        if current_height > max_height_norm:
            max_height_norm = current_height
            
    if max_height_norm == 0:
        return 1.0 # Sécurité si rien détecté
        
    print(f"DEBUG: Taille max détectée à l'écran : {max_height_norm*100:.1f}% de la hauteur image")
    
    # Formule : 1 unité (hauteur image) = X mètres
    # Si max_height_norm correspond à 1.70m
    # Alors le facteur pour convertir une distance normalisée en mètres est :
    conversion_factor = real_height_m / max_height_norm
    
    return conversion_factor