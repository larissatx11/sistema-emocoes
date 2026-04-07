import cv2

print("Verificando câmeras disponíveis...")

# Testa as primeiras 5 portas (0 a 4)
for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"[SUCESSO] Câmera encontrada no Índice {i}")
            h, w = frame.shape[:2]
            print(f"          Resolução: {w}x{h}")
        else:
            print(f"[ALERTA]  Índice {i} abre, mas não retorna imagem (Tela preta?)")
        cap.release()
    else:
        print(f"[FALHA]   Nenhuma câmera no Índice {i}")

print("\nConclusão:")
print("Use o número que deu [SUCESSO] na tela de configuração do seu Hórus.")