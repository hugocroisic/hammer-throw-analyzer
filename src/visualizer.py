# src/visualizer.py
import matplotlib.pyplot as plt

def show_final_graph(frame_indices, raw_speeds, smoothed_indices, smoothed_speeds, analysis_data):
    """Affiche le graphique final avec Matplotlib."""
    
    plt.figure(figsize=(12, 6))
    
    # Courbes
    plt.plot(frame_indices, raw_speeds, color='cornflowerblue', alpha=0.4, label='Vitesse Brute')
    plt.plot(smoothed_indices, smoothed_speeds, color='red', linewidth=2, label='Tendance')
    
    # Pics détectés
    plt.plot(analysis_data["peaks_indices"], analysis_data["peaks_values"], 
             "x", color='green', markersize=10, markeredgewidth=3, label="Pics")

    # Titres et légendes
    plt.title("Analyse Finale du Lancer")
    plt.xlabel("Frame")
    plt.ylabel("Vitesse (norm.)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Affichage des stats en console ici ou dans le main
    stats = analysis_data.get("stats", {})
    if stats:
        print(f"\n{'='*10} RÉSULTATS VISUELS {'='*10}")
        print(f"Progression : {stats['progression_pct']:.1f}%")
        for i, dur in enumerate(stats.get('durations', [])):
            print(f"Tour {i+1} : {dur:.2f}s")

    plt.show()