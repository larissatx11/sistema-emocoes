import cv2
import numpy as np

def get_emotion(face_roi, compiled_model, output_layer, input_shape):
    try:
        h, w = input_shape[2], input_shape[3]
        
        # 1. Redimensiona para 224x224
        resized_face = cv2.resize(face_roi, (w, h))
        
        # 2. Converte as cores de BGR (OpenCV) para RGB (PyTorch)
        rgb_face = cv2.cvtColor(resized_face, cv2.COLOR_BGR2RGB)
        
        # 3. Escala os pixels de 0~255 para 0.0~1.0
        normalized_face = rgb_face.astype(np.float32) / 255.0
        
        # 4. Aplica a Normalização Padrão (ImageNet Mean/Std) exigida pelo EfficientNet
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized_face = (normalized_face - mean) / std
        
        # 5. Prepara a matriz para o OpenVINO (De Altura, Largura, Canais -> Canais, Altura, Largura)
        input_image = normalized_face.transpose((2, 0, 1)) 
        input_image = np.expand_dims(input_image, 0) 
        
        # 6. Inferência
        results = compiled_model([input_image])[output_layer]
        
        # As 8 Emoções do AffectNet
        emotions = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Anger', 'Fear', 'Disgust', 'Contempt']
        
        index = np.argmax(results[0].flatten()) 
        return emotions[index]
        
    except Exception as e:
        # Se der erro, retorna Neutro para não quebrar o sistema
        return "Neutral"