import torchaudio
from speechbrain.inference.enhancement import SpectralMaskEnhancement

def procesar_audio(input_file, output_file):
    print(f"Cargando modelo de IA...")
    # Este modelo es excelente para limpiar ruido de fondo
    enhance_model = SpectralMaskEnhancement.from_hparams(
        source="speechbrain/metricgan-plus-voicebank",
        savedir="pretrained_models/metricgan"
    )

    print(f"Procesando {input_file}...")
    # Cargamos el audio
    noisy = enhance_model.load_audio(input_file).unsqueeze(0)
    
    # Aplicamos la mejora (aquí se quita el ruido)
    enhanced = enhance_model.enhance_batch(noisy, lengths=[1.0])

    # Guardamos el resultado
    # Nota: El modelo trabaja a 16000Hz por defecto
    torchaudio.save(output_file, enhanced.cpu().squeeze(0), 16000)
    print(f"¡Hecho! Audio guardado como: {output_file}")

# Pon aquí el nombre de tu archivo (asegúrate de que esté en la misma carpeta)
procesar_audio("audio.mp3", "resultado_estudio.wav")
