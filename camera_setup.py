import cv2
import numpy as np
import os
import json
import sys

def load_camera_configs():
    if not os.path.exists("cameras.json"):
        # JSON com suporte para HTTP e RTSP
        default_config = {
            "1": {
                "nome": "Conexao IP",
                "tipo": "http",
                "ip": "192.168.0.12",
                "porta": 8080,
                "caminho": "/video"
            },
            "2": {
                "nome": "Conexao RTSP",
                "tipo": "rtsp",
                "ip": "192.168.0.50",
                "porta": 554,
                "usuario": "admin",
                "senha": "sua_senha_aqui",
                "caminho": "/cam/realmonitor?channel=1&subtype=0"
            }
        }
        with open("cameras.json", "w") as f:
            json.dump(default_config, f, indent=4)
        return default_config
    
    with open("cameras.json", "r") as f:
        return json.load(f)

def find_available_cameras(max_tests=5):
    available_indices = []
    print(f"Buscando cameras USB (Testando 0 a {max_tests-1})...")
    for i in range(max_tests):
        temp_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if temp_cap.isOpened():
            ret, _ = temp_cap.read()
            if ret: available_indices.append(i)
            temp_cap.release()
    return available_indices

def run_setup_screen():
    screen = np.zeros((720, 1280, 3), dtype=np.uint8)
    step = 1
    found_cameras = []
    configs = load_camera_configs() 
    
    while True:
        screen[:] = (30, 30, 30)
        h, w = screen.shape[:2]
        center_x = w // 2
        
        cv2.putText(screen, "SISTEMA HORUS-RA - SELECAO DE CAMERA", (center_x - 350, 80), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2)
        
        if step == 1:
            cv2.putText(screen, "Escolha o perfil de camera:", (center_x - 200, 180), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.putText(screen, "[0] Webcam USB Local / DroidCam USB", (center_x - 200, 250), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            y_pos = 320
            for key, conf in configs.items():
                nome = conf.get("nome", "Sem Nome")
                tipo = conf.get("tipo", "http").upper()
                ip = conf.get("ip", "0.0.0.0")
                
                # Mostra o nome, o IP e o tipo de protocolo na tela
                msg = f"[{key}] {nome} ({tipo} - {ip})"
                cv2.putText(screen, msg, (center_x - 200, y_pos), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_pos += 60
            
            cv2.putText(screen, "Pressione o numero correspondente... (Q para Sair)", (center_x - 250, 650), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

        elif step == 2:
            cv2.putText(screen, "Cameras USB encontradas:", (center_x - 200, 200), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            if not found_cameras:
                cv2.putText(screen, "Nenhuma camera encontrada!", (center_x - 180, 350), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                y = 300
                for idx in found_cameras:
                    cv2.putText(screen, f"[{idx}] Camera Index {idx}", (center_x - 200, y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    y += 60
            cv2.putText(screen, "[ESC] Voltar", (center_x - 100, 650), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        cv2.imshow("Setup", screen)
        key = cv2.waitKey(30)
        if key == ord('q'): sys.exit()

        if step == 1:
            if key == ord('0'):
                cv2.putText(screen, "Buscando cameras...", (center_x - 150, 600), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
                cv2.imshow("Setup", screen)
                cv2.waitKey(1)
                found_cameras = find_available_cameras()
                step = 2
            elif key != -1:
                char_key = chr(key & 0xFF)
                if char_key in configs:
                    cv2.destroyWindow("Setup")
                    return "2", configs[char_key] 

        elif step == 2:
            if key == 27: step = 1
            elif key != -1:
                digit = key - 48
                if digit in found_cameras:
                    cv2.destroyWindow("Setup")
                    return "1", str(digit)