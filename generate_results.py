import pandas as pd
import seaborn as sns
import os
from fpdf import FPDF
from violin import violin
from timeline_plot import timeline_plot

def generate_results(now, timestamps, emotions_results, headposes, gaze_vectors, EMOTION_THRESHOLD):
    print('--- Iniciando Pós-processamento (Vídeo) ---')  
    
    # 1. Configuração de Diretórios
    BASE_RESULTADOS = "resultados"
    PASTA_VIDEOS = os.path.join(BASE_RESULTADOS, "Videos")
    
    # Cria pasta se não existir
    if not os.path.exists(PASTA_VIDEOS):
        os.makedirs(PASTA_VIDEOS)
        
    # Cria a string de tempo única para este relatório
    timestring = f'{now.year}{now.month}{now.day}{now.hour}{now.minute}{now.second}'
    
    # Caminho base para salvar arquivos (dentro da pasta Videos)
    path_base = os.path.join(PASTA_VIDEOS, timestring)

    # SALVAMENTO DOS CSVs
    df_emotions = pd.DataFrame(list(zip(timestamps, emotions_results)), columns=['timestamp', 'emotion'])
    df_emotions['time_seconds'] = (df_emotions['timestamp'] - df_emotions['timestamp'].min())
    df_emotions.to_csv(f'{path_base}_rawEmotionsResults.csv')
    
    df_headposes = pd.DataFrame(list(zip(timestamps, headposes)), columns=['timestamp', 'headpose'])
    df_headposes.to_csv(f'{path_base}_rawHeadposeResults.csv')
    
    df_gaze = pd.DataFrame(list(zip(timestamps, gaze_vectors)), columns=['timestamp', 'gaze_vector'])
    df_gaze.to_csv(f'{path_base}_rawGazeVectorsResults.csv')
    
    # Processamento de contagem
    occurrences = list(df_emotions['emotion'].values)
    counts = {'neutral': 0, 'happy': 0, 'sad': 0, 'surprise': 0, 'anger': 0}
    max_consecutive = EMOTION_THRESHOLD
    current_count = 0
    current_val = None

    for value in occurrences:
        if value != current_val:
            current_val = value
            current_count = 1
        else:
            current_count += 1
            if current_count == max_consecutive:
                counts[current_val] += 1
                current_count = 0
    if current_count == max_consecutive:
        counts[current_val] += 1

    print(f"Contagem Final: {counts}")

    # GRÁFICOS
    # Gráfico de Barras
    emotions_proc = pd.DataFrame(counts.items(), columns=['emotion', 'count'])
    ax = emotions_proc.plot.bar(x='emotion', y='count', rot=0, title=f'Emotions bar plot using Threshold {EMOTION_THRESHOLD}')
    for i in range(len(emotions_proc['emotion'])):
        ax.text(i, emotions_proc['count'][i], emotions_proc['count'][i], ha='center')
    
    fig = ax.get_figure()
    img_barras = f'{path_base}_emotionDistribution.png'
    fig.savefig(img_barras)
    emotions_proc.to_csv(f'{path_base}_EmotionsProcessed.csv')
    
    img_violin = None
    img_timeline = None
    
    if len(emotions_results) != 0:
        violin(f'{path_base}_rawEmotionsResults.csv', path_base) # Passando path_base como 'timestring'
        timeline_plot(f'{path_base}_rawEmotionsResults.csv', path_base)
        
        # Os nomes salvos pelas funções auxiliares (precisa confirmar se elas usam f'{timestring}...')
        img_violin = f'{path_base}_emotionViolin.png'
        img_timeline = f'{path_base}_timeline_emotions.png'

    # PDF
    print("Gerando PDF...")
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        # PÁGINA 1: Capa e Resumo
        pdf.add_page()
        
        # Título
        pdf.set_font("Arial", "B", 20)
        pdf.cell(0, 15, "Relatório de Monitoramento de Emoções - Vídeo", ln=True, align="C")
        
        # Subtítulo com Data
        pdf.set_font("Arial", "", 12)
        pdf.cell(0, 10, f"Data da captura: {now.strftime('%d/%m/%Y às %H:%M')}", ln=True, align="C")
        pdf.ln(10)
        
        # Tabela de Resumo Estatístico
        pdf.set_font("Arial", "B", 14)
        pdf.cell(0, 10, "Resumo das Emoções Detectadas", ln=True)
        
        pdf.set_font("Arial", "", 12)
        total_eventos = sum(counts.values())
        pdf.cell(0, 8, f"Total de eventos validados (Threshold {EMOTION_THRESHOLD}): {total_eventos}", ln=True)
        pdf.ln(5)
        
        # Lista as contagens
        page_width = pdf.w - 2 * pdf.l_margin
        col_width = page_width / len(counts)
        
        pdf.set_font("Arial", "B", 11)
        # Cabeçalho da tabela
        for emotion in counts.keys():
            pdf.cell(col_width, 10, emotion.capitalize(), border=1, align="C")
        pdf.ln()
        
        pdf.set_font("Arial", "", 11)
        # Valores da tabela
        for emotion in counts.keys():
            pdf.cell(col_width, 10, str(counts[emotion]), border=1, align="C")
        pdf.ln(20)
                
        # Inserir Gráfico de Barras (Distribuição)
        if img_barras and os.path.exists(img_barras):
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 10, "Distribuição Geral", ln=True)
            # x=10 (margem), w=190 (largura quase total da A4)
            pdf.image(img_barras, x=15, w=180)
            pdf.ln(10)
        
        # PÁGINA 2: Análise Temporal (Timeline)
        if img_timeline and os.path.exists(img_timeline):
            pdf.add_page()
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 10, "Linha do Tempo das Emoções", ln=True)
            pdf.set_font("Arial", "", 10)
            pdf.cell(0, 10, "Frequência de aparição ao longo dos segundos de gravação.", ln=True)
            
            # Ajustando imagem grande (landscape) para caber na página
            pdf.image(img_timeline, x=10, w=190)
            
        # PÁGINA 3: Densidade (Violin Plot)
        if img_violin and os.path.exists(img_violin):
            pdf.add_page()
            pdf.set_font("Arial", "B", 14)
            pdf.cell(0, 10, "Densidade e Distribuição (Violin Plot)", ln=True)
            pdf.set_font("Arial", "", 10)
            pdf.cell(0, 10, "Concentração das emoções no decorrer do tempo.", ln=True)
            
            pdf.image(img_violin, x=15, w=180)
            
        nome_pdf = f"{path_base}_Relatorio.pdf"
        pdf.output(nome_pdf)
        print(f"Relatório salvo em: {nome_pdf}")
        
    except Exception as e:
        print(f"Erro ao gerar PDF: {e}")