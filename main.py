import sys
import cv2
import numpy as np
import time
import datetime
import math
import openvino as ov

# --- TRANSPLANTE PYTORCH ---
import torch
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load

from hsemotion.facial_emotions import HSEmotionRecognizer

from camera_setup import run_setup_screen
from drawing_utils import line, intersection, intersection_check, draw_gaze_line, draw_spark
from inference_utils import get_emotion
from generate_results import generate_results

EMOTION_THRESHOLD = 5

def usage():
    print("""
    Gaze estimation demo
    'f': Flip image
    'l': Laser mode on/off
    'b': Boundary box on/off
    'r': Rotacionar tela (Horizontal/Vertical)
    's': Start/Stop Capture
    'q': Quit
    """)

def main():
    now = datetime.datetime.now()
    
    emotions_results = []
    timestamps = []
    headposes = []
    gaze_vectors = []
    capture_frame_count = 0
    
    selected_mode, selected_data = run_setup_screen()
    cam = None
    
    if selected_mode == "1":
        idx = int(selected_data)
        print(f"Iniciando Webcam USB Index {idx}...")
        cam = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        
    elif selected_mode == "2":
        config = selected_data 
        tipo = config.get("tipo", "http").lower()
        ip = config.get("ip", "")
        porta = config.get("porta", "")
        caminho = config.get("caminho", "")

        # Monta a string de conexão dependendo do protocolo
        if tipo == "http":
            URL_VIDEO = f"http://{ip}:{porta}{caminho}"
            print(f"Conectando via HTTP em {URL_VIDEO}...")
            
        elif tipo == "rtsp":
            user = config.get("usuario", "")
            pwd = config.get("senha", "")
            # Formato RTSP: rtsp://usuario:senha@ip:porta/caminho
            URL_VIDEO = f"rtsp://{user}:{pwd}@{ip}:{porta}{caminho}"
            print(f"Conectando via RTSP na câmera {ip}...")
            
        else:
            print("Protocolo desconhecido! Tentando como HTTP...")
            URL_VIDEO = f"http://{ip}:{porta}{caminho}"
            
        cam = cv2.VideoCapture(URL_VIDEO)
        
    if cam is None or not cam.isOpened():
        print("Erro: Câmera não detectada ou conexão recusada.")
        sys.exit()

    camx, camy = 1280, 720
    cam.set(cv2.CAP_PROP_FRAME_WIDTH , camx)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, camy)

    print("Carregando modelos OpenVINO...")
    ie = ov.Core()
    
    model_face = ie.read_model(model="model/face-detection-retail-0004.xml")
    compiled_face = ie.compile_model(model=model_face, device_name="CPU")
    input_face_layer = compiled_face.input(0)
    output_face_layers = compiled_face.output(0)
    _, _, h_det, w_det = input_face_layer.shape 
    
    # Antes: model="model/emotions-recognition-retail-0003.xml"
    #model_emotions = ie.read_model(model="model/emotions-efficientnet-b0.xml")
    #compiled_emotions_model = ie.compile_model(model=model_emotions, device_name="CPU")
    #input_emo_layer = compiled_emotions_model.input(0)
    #output_emo_layer = compiled_emotions_model.output(0)
    
    print("Carregando IA de Emoções (AffectNet/PyTorch)...")
    recognizer = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf', device='cpu')
    
    # Verifica se a dimensão é dinâmica. Se for, usa o padrão do EfficientNet (224x224)
    #if input_emo_layer.partial_shape[2].is_dynamic:
    #    h_emo, w_emo = 224, 224
    #else:
    #    h_emo = input_emo_layer.partial_shape[2].get_length()
    #    w_emo = input_emo_layer.partial_shape[3].get_length()
    
    model_lm = ie.read_model(model="model/facial-landmarks-35-adas-0002.xml")
    compiled_lm = ie.compile_model(model=model_lm, device_name="CPU")
    input_lm_layer = compiled_lm.input(0)
    output_lm_layer = compiled_lm.output(0)
    _, _, h_lm, w_lm = input_lm_layer.shape 
    
    model_hp = ie.read_model(model="model/head-pose-estimation-adas-0001.xml")
    compiled_hp = ie.compile_model(model=model_hp, device_name="CPU")
    output_hp_yaw = compiled_hp.output(0)  
    output_hp_pitch = compiled_hp.output(1) 
    output_hp_roll = compiled_hp.output(2)  
    
    model_gaze = ie.read_model(model="model/gaze-estimation-adas-0002.xml")
    compiled_gaze = ie.compile_model(model=model_gaze, device_name="CPU")
    output_gaze_layer = compiled_gaze.output(0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 0.5
    color = (255, 0, 0)
    thickness = 2
    org = (50, 50)
    
    laser_flag_after = False # Começa com os lasers desligados
    flip_flag = True
    spark_flag = True
    init_flag = False
    boundary_box_flag = True
    rotate_state = 0
    
    frame_count = 0
    usage()
    print("\nPressione 's' para começar a captura de dados, 'q' para sair")

    while True:
        ret, img = cam.read()
        if not ret:
            print("Sinal de vídeo perdido.")
            break
            
        frame_count += 1
        
        if rotate_state == 1:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rotate_state == 2:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
        if flip_flag: img = cv2.flip(img, 1)
        out_img = img.copy() 
        
        resized_img = cv2.resize(img, (w_det, h_det))
        input_img = resized_img.transpose((2, 0, 1))
        input_img = input_img.reshape((1, 3, h_det, w_det)).astype(np.float32)
        
        res_det = compiled_face([input_img])[output_face_layers] 
        
        gaze_lines = []
        emotion = "N/A"
        gaze_txt = "N/A"
        pose_txt = "N/A"

        for obj in res_det[0][0]: 
            confidence = obj[2]
            
            if confidence > 0.75:
                xmin = max(0, abs(int(obj[3] * img.shape[1])))
                ymin = max(0, abs(int(obj[4] * img.shape[0])))
                xmax = min(img.shape[1], abs(int(obj[5] * img.shape[1])))
                ymax = min(img.shape[0], abs(int(obj[6] * img.shape[0])))
                
                face_roi = img[ymin:ymax, xmin:xmax]
                if face_roi.size == 0: continue

                #emotion = get_emotion(face_roi, compiled_emotions_model, output_emo_layer, input_emo_layer.shape)
                emotion, scores = recognizer.predict_emotions(face_roi)
                
                """try:
                    path_img = f"images/{emotion}.jpg"
                    vid = cv2.imread(path_img)
                    if vid is not None:
                        cv2.imshow('Emotion', vid)
                except Exception:
                    pass """
                    
                face_lm_in = cv2.resize(face_roi, (w_lm, h_lm)).transpose((2,0,1)).reshape(1, 3, h_lm, w_lm).astype(np.float32)
                res_hp = compiled_hp([face_lm_in])
                yaw = res_hp[output_hp_yaw][0][0]
                pitch = res_hp[output_hp_pitch][0][0]
                roll = res_hp[output_hp_roll][0][0]
                pose_txt = f'head pose: y ={yaw:.2f}, p={pitch:.2f}, r={roll:.2f}'

                if boundary_box_flag:
                    cv2.rectangle(out_img, (xmin, ymin), (xmax, ymax), (255,255,0), 2)
                    cv2.putText(out_img, f"{emotion} {int(confidence*100)}%", (xmin, ymin-10), font, 0.5, (255,255,0), 1)

                res_lm = compiled_lm([face_lm_in])[output_lm_layer]
                lm = res_lm[0][:8].reshape(4, 2)
                
                eye_sizes = [ abs(int((lm[0][0]-lm[1][0]) * face_roi.shape[1])), abs(int((lm[3][0]-lm[2][0]) * face_roi.shape[1])) ]
                eye_centers = [ 
                    [ int(((lm[0][0]+lm[1][0])/2 * face_roi.shape[1])), int(((lm[0][1]+lm[1][1])/2 * face_roi.shape[0])) ], 
                    [ int(((lm[3][0]+lm[2][0])/2 * face_roi.shape[1])), int(((lm[3][1]+lm[2][1])/2 * face_roi.shape[0])) ] 
                ]
                
                if eye_sizes[0] < 4 or eye_sizes[1] < 4:
                    if init_flag: gaze_vectors.append([0,0]) 
                    continue

                if init_flag:
                    emotions_results.append(emotion)
                    timestamps.append(time.time())
                    headposes.append([yaw, pitch, roll])
                    capture_frame_count += 1

                eyes = []
                ratio = 0.7
                for i in range(2):
                    cx, cy = eye_centers[i]
                    es = eye_sizes[i]
                    
                    x1, x2 = int(cx - es*ratio), int(cx + es*ratio)
                    y1, y2 = int(cy - es*ratio), int(cy + es*ratio)
                    
                    eye_crop = face_roi[max(0,y1):y2, max(0,x1):x2]
                    if eye_crop.size == 0: eye_crop = np.zeros((60,60,3), dtype=np.uint8)
                    
                    eye_img = cv2.resize(eye_crop, (60, 60))
                    
                    if boundary_box_flag:
                        cv2.rectangle(out_img, (x1+xmin,y1+ymin), (x2+xmin,y2+ymin), (0,255,0), 2)

                    if roll != 0:
                        rotMat = cv2.getRotationMatrix2D((30, 30), roll, 1.0)
                        eye_img = cv2.warpAffine(eye_img, rotMat, (60, 60), flags=cv2.INTER_LINEAR)
                    
                    eye_img = eye_img.transpose((2, 0, 1)).reshape((1, 3, 60, 60)).astype(np.float32)
                    eyes.append(eye_img)

                hp_angle = np.array([[yaw, pitch, 0]], dtype=np.float32)
                res_gaze = compiled_gaze([eyes[0], eyes[1], hp_angle])
                gaze_vec = res_gaze[output_gaze_layer][0]
                gaze_vec_norm = gaze_vec / np.linalg.norm(gaze_vec)
                
                vcos, vsin = math.cos(math.radians(roll)), math.sin(math.radians(roll))
                tmpx =  gaze_vec_norm[0]*vcos + gaze_vec_norm[1]*vsin
                tmpy = -gaze_vec_norm[0]*vsin + gaze_vec_norm[1]*vcos
                gaze_vec_norm = [tmpx, tmpy]
                
                gaze_txt = f'gaze angles: h={tmpx:.2f}, v={tmpy:.2f}'

                if init_flag: gaze_vectors.append(gaze_vec_norm)

                for i in range(2):
                    coord1 = (eye_centers[i][0] + xmin, eye_centers[i][1] + ymin)
                    coord2 = (eye_centers[i][0] + xmin + int(tmpx * 3000),
                              eye_centers[i][1] + ymin - int(tmpy * 3000))
                    gaze_lines.append([coord1, coord2, False])

        if spark_flag:
            for g1 in range(len(gaze_lines)):
                for g2 in range(g1+1, len(gaze_lines)):
                    if gaze_lines[g1][2] or gaze_lines[g2][2]: continue 
                    x1, y1 = gaze_lines[g1][0], gaze_lines[g1][1]
                    x2, y2 = gaze_lines[g2][0], gaze_lines[g2][1]
                    if intersection_check(x1, y1, x2, y2):
                        l1, l2 = line(x1, y1), line(x2, y2) 
                        x, y = intersection(l1, l2) 
                        gaze_lines[g1][1] = gaze_lines[g2][1] = [int(x), int(y)]
                        gaze_lines[g1][2] = gaze_lines[g2][2] = True
                            
        for gl in gaze_lines:
            draw_gaze_line(out_img, gl[0], gl[1], laser_flag_after)
            if gl[2]: draw_spark(out_img, (gl[1][0], gl[1][1]))

        cv2.putText(out_img, emotion, org, font, fontScale, color, thickness, cv2.LINE_AA)
        cv2.putText(out_img, gaze_txt, (20,400), font, fontScale, color, thickness, cv2.LINE_AA)
        cv2.putText(out_img, pose_txt, (20,350), font, fontScale, color, thickness, cv2.LINE_AA)
        
        status_txt = "Capturing data" if init_flag else "Capture paused"
        color_st = (0, 0, 255) if init_flag else (0, 255, 0)
        cv2.putText(out_img, status_txt, (500, 350), font, 0.8, color_st, 2)

        ALTURA_MAXIMA = 720 # posso mudar esse valor para o que ficar melhor no meu monitor
        
        h_out, w_out = out_img.shape[:2]
        
        # Descobre a escala necessária para a altura bater com o limite
        escala = ALTURA_MAXIMA / h_out
        nova_largura = int(w_out * escala)
        
        # Cria uma cópia redimensionada apenas para mostrar na tela, sem amassar a imagem
        img_exibicao = cv2.resize(out_img, (nova_largura, ALTURA_MAXIMA))
        
        cv2.imshow("gaze", img_exibicao)

        key = cv2.waitKey(1)
        if key == ord('q'): break
        if key == ord('s'): init_flag = not init_flag
        if key == ord('l'): laser_flag_after = not laser_flag_after
        if key == ord('f'): flip_flag = not flip_flag
        if key == ord('b'): boundary_box_flag = not boundary_box_flag
        if key == ord('r'): 
            # Vai de 0 para 1, de 1 para 2, e de 2 volta pro 0
            rotate_state = (rotate_state + 1) % 3

    print("RELATÓRIO FINAL")
    print(f"Frames Processados: {frame_count}")
    print(f"Frames Gravados: {capture_frame_count}")
    print(f"Emoções: {len(emotions_results)}")
    
    cv2.destroyAllWindows()
    cam.release()
    
    if capture_frame_count > 0:
        try:
            generate_results(now, timestamps, emotions_results, headposes, gaze_vectors, EMOTION_THRESHOLD)
        except Exception as e:
            print(f"Erro ao gerar resultados: {e}")

if __name__ == '__main__':
    main()