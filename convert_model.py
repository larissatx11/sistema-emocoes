import torch
import timm
import openvino as ov

print("1. Carregando a arquitetura EfficientNet-B0 para 8 emoções...")
# Em um cenário real, você apontaria para o arquivo .pt com os pesos baixados do GitHub/HuggingFace:
# modelo_pytorch.load_state_dict(torch.load('pesos_affectnet_8_classes.pt'))
modelo_pytorch = timm.create_model('efficientnet_b0', pretrained=False, num_classes=8)

# É obrigatório colocar o modelo em modo de avaliação antes de converter
modelo_pytorch.eval()

print("2. Definindo o formato da imagem (Input Shape)...")
# Modelos modernos geralmente usam imagens 224x224 (diferente dos 64x64 do seu modelo antigo)
# O formato é: [Batch=1, Canais=3, Altura=224, Largura=224]
exemplo_input = torch.randn(1, 3, 224, 224)

print("3. Convertendo PyTorch para OpenVINO (IR)...")
# O OpenVINO faz a varredura na rede neural e otimiza as camadas para CPU
modelo_ov = ov.convert_model(modelo_pytorch, example_input=exemplo_input)

print("4. Salvando os arquivos do modelo...")
# Isso vai gerar o arquivo .xml (arquitetura) e o .bin (pesos)
ov.save_model(modelo_ov, "model/emotions-efficientnet-b0.xml")

print("Sucesso! Os arquivos .xml e .bin foram gerados na pasta 'model/'.")