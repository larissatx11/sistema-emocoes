import cv2
import numpy as np

def get_emotion(face_roi, compiled_model, output_layer, input_shape):
    try:
        h, w = input_shape[2], input_shape[3]
        resized_face = cv2.resize(face_roi, (w, h))
        input_image = resized_face.transpose((2, 0, 1)) 
        input_image = np.expand_dims(input_image, 0).astype(np.float32) 
        
        results = compiled_model([input_image])[output_layer]
        
        # NOVA LISTA COM 8 EMOÇÕES!
        emotions = ['Neutral', 'Happy', 'Sad', 'Surprise', 'Anger', 'Fear', 'Disgust', 'Contempt']
        
        index = np.argmax(results[0].flatten()) 
        return emotions[index]
    except Exception:
        return "Neutral"