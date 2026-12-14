import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# 1. DATOS DE LAS 6 EJECUCIONES (n_examples = 2^20 = 1,048,576, 16 épocas)
# ==============================================================================
configs = [
    'Batch 256\n(65,536 it)',
    'Batch 1024\n(16,384 it)',
    'Batch 2048\n(8,192 it)',
    'Batch 4096\n(4,096 it)',
    'Batch 8192\n(2,048 it)',
    'Batch 16384\n(1,024 it)'
]

# Tiempos en milisegundos (ms)
t_bwd = np.array([5365.174, 1552.597, 834.226, 629.528, 501.144, 462.974])
t_fwd = np.array([3034.456, 909.471, 471.693, 341.070, 266.403, 295.763])
t_upd = np.array([1153.850, 309.833, 158.776,  78.901,  40.672,  21.072])
t_h2d = np.array([664.808, 166.730,  95.902,  59.611,  41.896,  33.400])
t_tot = np.array([10619.011, 3033.497, 1608.784, 1134.485, 863.634, 820.569])

# ==============================================================================
# 2. CONFIGURACIÓN DE LA FIGURA ÚNICA (BARRAS AGRUPADAS EN ESCALA LOG)
# ==============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(13, 6.8))

x = np.arange(len(configs))
width = 0.19

# Dibujar las 4 barras por grupo con sus colores distintivos
rects1 = ax.bar(x - 1.5*width, t_bwd, width, label='Backward Pass (5 capas)', color='#E63946', edgecolor='black')
rects2 = ax.bar(x - 0.5*width, t_fwd, width, label='Forward Pass (5 capas)',  color='#457B9D', edgecolor='black')
rects3 = ax.bar(x + 0.5*width, t_upd, width, label='Actualización SGD (SAXPY)', color='#2A9D8F', edgecolor='black')
rects4 = ax.bar(x + 1.5*width, t_h2d, width, label='Transferencia H2D',       color='#E9C46A', edgecolor='black')

# Escala logarítmica con margen superior holgado para los cuadros de Total GPU
ax.set_yscale('log')
ax.set_ylim(10, 24000)

ax.set_ylabel('Tiempo de Ejecución (ms) - Escala Logarítmica', fontsize=11, fontweight='bold')
ax.set_title('Tiempos por Operación en GPU según Tamaño de Batch (Red 5 Capas CUDA - 16 Épocas)',
             fontsize=13, fontweight='bold', pad=42)
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=10, fontweight='bold')
ax.grid(True, which='both', linestyle='--', linewidth=0.6, alpha=0.7)

# Leyenda horizontal ubicada fuera del área de datos, justo debajo del título
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.08), ncol=4,
          fontsize=9.5, frameon=True, facecolor='white', framealpha=0.95)

# Etiquetas con el valor en ms rotadas verticalmente encima de cada barra
for rects in [rects1, rects2, rects3, rects4]:
    for rect in rects:
        h = rect.get_height()
        label_txt = f'{h:.0f}' if h >= 100 else f'{h:.1f}'
        ax.text(rect.get_x() + rect.get_width()/2, h * 1.12, label_txt,
                ha='center', va='bottom', fontsize=8, fontweight='bold', rotation=90, color='#222222')

# Cuadros resumen de Tiempo Total GPU perfectamente visibles sin obstrucciones
for i, total in enumerate(t_tot):
    ax.text(x[i], 14500, f'Total GPU:\n{total:,.1f} ms',
            ha='center', va='center', fontsize=8.5, fontweight='bold', color='#1D3557',
            bbox=dict(boxstyle='round,pad=0.32', facecolor='#F1FAEE', edgecolor='#457B9D', lw=1))

plt.tight_layout()
plt.savefig('tiempos_cuda_unico.png', dpi=300, bbox_inches='tight')
plt.show()