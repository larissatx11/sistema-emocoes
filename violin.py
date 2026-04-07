import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def violin(csv_path,timestring):
    df = pd.read_csv(csv_path)
    df['time_seconds2'] = (df['timestamp'] - df['timestamp'].min())
    colors = {
        'neutral': 'green',
        'surprise': 'orange',
        'sad': 'purple',
        'happy': 'blue',
        'anger': 'red'
    }

    # Ajustar o tamanho da figura
    figsize = (12, 1.2 * len(df['emotion'].unique()))

    # Criar a figura
    plt.figure(figsize=figsize)

    # Criar o violinplot com a paleta de cores definida
    sns.violinplot(df, x='time_seconds2', y='emotion', inner='box', palette=colors, hue='emotion')

    # Remover as bordas indesejadas
    sns.despine(top=True, right=True, bottom=True, left=True)

    # Exibir o gráfico
    plt.savefig(f'{timestring}_emotionViolin.png')