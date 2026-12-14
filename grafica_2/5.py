import matplotlib.pyplot as plt
import numpy as np

# Datos obtenidos de la ejecucion en CUDA (khipu)
fases = [
    'Backward Pass (5 capas)',
    'Forward Pass (5 capas)',
    'Actualización SGD (SAXPY)',
    'Transferencia H2D (Batches)',
    'Overhead / Sincronización GPU',
]

# Tiempos en milisegundos
# Nota: La diferencia entre el total GPU (10619.011 ms) y la suma de las 4 fases (10218.288 ms)
# corresponde al overhead de los eventos CUDA y lanzamientos de kernels (~400.723 ms)
tiempos_ms = [5365.174, 3034.456, 1153.850, 664.808, 400.723]
tiempo_total_ms = sum(tiempos_ms)
porcentajes = [(t / tiempo_total_ms) * 100 for t in tiempos_ms]

colores = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A', '#8D99AE', '#6D597A']

# Configurar estilo visual
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [1.4, 1]})
fig.suptitle('Desglose de Tiempos de Ejecución: Red Neuronal en CUDA (16 Épocas / 65,536 Batches)',
             fontsize=14, fontweight='bold', y=0.98)

# ==============================================================================
# GRÁFICO 1: Barras Horizontales (Tiempos en ms y porcentaje)
# ==============================================================================
y_pos = np.arange(len(fases))
bars = ax1.barh(y_pos, tiempos_ms, color=colores, edgecolor='black', height=0.6, alpha=0.9)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(fases, fontsize=10, fontweight='bold')
ax1.invert_yaxis()  # La fase más lenta arriba
ax1.set_xlabel('Tiempo de Ejecución (ms)', fontsize=11, fontweight='bold')
ax1.set_title('Tiempo Absoluto por Fase (ms)', fontsize=12, fontweight='bold', pad=12)
ax1.set_xlim(0, max(tiempos_ms) * 1.25)

# Añadir etiquetas con el valor exacto en ms y porcentaje al final de cada barra
for bar, t, pct in zip(bars, tiempos_ms, porcentajes):
    ax1.text(bar.get_width() + 80, bar.get_y() + bar.get_height()/2,
             f'{t:,.2f} ms ({pct:.2f}%)',
             va='center', ha='left', fontsize=9.5, fontweight='bold', color='#222222')

# ==============================================================================
# GRÁFICO 2: Gráfico de Anillo (Distribución del Entrenamiento en GPU)
# ==============================================================================
fases_gpu = fases[:-1]
tiempos_gpu = tiempos_ms[:-1]
colores_gpu = colores[:-1]

wedges, texts, autotexts = ax2.pie(
    tiempos_gpu,
    labels=None,
    autopct=lambda pct: f'{pct:.1f}%' if pct > 4 else '',
    pctdistance=0.78,
    startangle=140,
    colors=colores_gpu,
    wedgeprops=dict(width=0.42, edgecolor='white', linewidth=2)
)

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(9.5)
    autotext.set_fontweight('bold')

# Texto central del anillo
ax2.text(0, 0, 'Total GPU\n10.62 s\n(663.7 ms/época)',
         ha='center', va='center', fontsize=10.5, fontweight='bold', color='#1D3557')

ax2.set_title('Distribución del Tiempo en GPU', fontsize=12, fontweight='bold', pad=12)
ax2.legend(wedges, fases_gpu, loc='lower center', bbox_to_anchor=(0.5, -0.18),
           ncol=2, frameon=False, fontsize=9)

plt.tight_layout()
plt.savefig('tiempocuda.png')
