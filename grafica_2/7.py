import matplotlib.pyplot as plt
import numpy as np

configs = [
    'CPU\n1 hilo', 'CPU\n2 hilos', 'CPU\n4 hilos', 'CPU\n8 hilos',
    'CPU\n12 hilos', 'CPU\n16 hilos', 'CPU\n24 hilos', 'GPU\nCUDA'
]

# Tiempos en milisegundos (ms) para Batch 8192
t_bwd = np.array([11177.328, 5485.057, 2682.792, 1403.787, 954.151, 691.066, 469.645, 501.144])
t_fwd = np.array([ 6801.279, 3288.158, 1545.669,  826.486, 568.607, 415.123, 297.696, 266.403])
t_upd = np.array([   14.176,   16.199,   16.090,   21.852,  30.145,  42.298,  58.705,  40.672])
t_rst = np.array([    3.496,   42.708,   29.718,   18.276,  41.853,  56.045, 131.567,  41.896])
t_tot = np.array([17996.279, 8832.121, 4274.270, 2270.400, 1594.756, 1204.532, 957.614, 863.634])

plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(13.5, 7.2))

x = np.arange(len(configs))
width = 0.19

rects1 = ax.bar(x - 1.5*width, t_bwd, width, label='Backward Pass',           color='#E63946', edgecolor='black')
rects2 = ax.bar(x - 0.5*width, t_fwd, width, label='Forward Pass',            color='#457B9D', edgecolor='black')
rects3 = ax.bar(x + 0.5*width, t_upd, width, label='Actualización SGD',       color='#2A9D8F', edgecolor='black')
rects4 = ax.bar(x + 1.5*width, t_rst, width, label='Resto (CPU) / H2D (GPU)', color='#E9C46A', edgecolor='black')

ax.set_yscale('log')
# Techo ampliado a 95,000 para evitar choques con las etiquetas verticales
ax.set_ylim(1, 95000)
ax.set_ylabel('Tiempo de Ejecución (ms) - Escala Logarítmica', fontsize=11, fontweight='bold')
ax.set_title('Comparación CPU (1–24 Hilos) vs GPU CUDA — Batch 8192 (16 Épocas)',
             fontsize=13, fontweight='bold', pad=48)
ax.set_xticks(x)
ax.set_xticklabels(configs, fontsize=10, fontweight='bold')
ax.grid(True, which='both', linestyle='--', linewidth=0.6, alpha=0.7)

# Resaltar columna GPU
ax.axvspan(6.5, 7.5, color='#A8DADC', alpha=0.22, zorder=0)

ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.08), ncol=4,
          fontsize=9.5, frameon=True, facecolor='white', framealpha=0.95)

for rects in [rects1, rects2, rects3, rects4]:
    for rect in rects:
        h = rect.get_height()
        label_txt = f'{h:.0f}' if h >= 100 else f'{h:.1f}'
        ax.text(rect.get_x() + rect.get_width()/2, h * 1.13, label_txt,
                ha='center', va='bottom', fontsize=7.8, fontweight='bold', rotation=90, color='#222222')

# Cuadros de Total elevados a y=50000 para dejar aire sobre la barra más alta
for i, total in enumerate(t_tot):
    is_gpu = (i == len(t_tot) - 1)
    ax.text(x[i], 50000, f'Total:\n{total:,.1f} ms',
            ha='center', va='center', fontsize=8.3, fontweight='bold',
            color='#FFFFFF' if is_gpu else '#1D3557',
            bbox=dict(boxstyle='round,pad=0.32',
                      facecolor='#1D3557' if is_gpu else '#F1FAEE',
                      edgecolor='#457B9D', lw=1))

plt.tight_layout()
plt.savefig('comparacion_cpu_gpu_batch8192.png', dpi=300, bbox_inches='tight')
plt.show()