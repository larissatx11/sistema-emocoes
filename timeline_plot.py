import pandas as pd
import matplotlib.pyplot as plt
def timeline_plot(csv_path,timestring):
    colors = {
        'neutral': 'green',
        'surprise': 'orange',
        'sad': 'purple',
        'happy': 'blue',
        'anger': 'red'
    }
    df = pd.read_csv(csv_path)
    df['time_seconds'] = (df['timestamp'] - df['timestamp'].min())

    # Criando uma figura e os subplots
    fig, axs = plt.subplots(nrows=len(df['emotion'].unique()), sharex=True, figsize=(16, 12))

    # Iterando sobre cada emoção e criando um histograma para ela
    for ax, (emotion, group) in zip(axs, df.groupby('emotion')):
        ax.hist(group['time_seconds'], bins=30, color=colors[emotion], edgecolor='black')
        ax.set_title(emotion)
        ax.set_ylabel('Frequency')

    # Adicionando o rótulo do eixo x no último subplot
    axs[-1].set_xlabel('Time (seconds)')

    # Ajustando o layout para evitar sobreposição
    plt.tight_layout()
    plt.savefig(f'{timestring}_timeline_emotions.png')
    # Exibindo o gráfico
    #plt.show()