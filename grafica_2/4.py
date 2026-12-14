import numpy as np
import matplotlib.pyplot as plt

# Estilo optimizado para diapositivas Beamer
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial'],
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.35,
})

C_PHASES = {
    'forward': '#0072B2',
    'backward': '#56B4E9',
    'update': '#D55E00',
    'resto': '#999999'
}

# Datos directos (12 hilos)
tiempo_total = 1.684450
fases_t = ['Backward', 'Forward', 'Resto\n(Barrera)', 'Update\n(SGD)']
tiempos = [0.946695, 0.591228, 0.121088, 0.025439]
colores_t = [C_PHASES['backward'], C_PHASES['forward'], C_PHASES['resto'], C_PHASES['update']]

fases_papi = ['FW', 'BW', 'SGD']
colores_papi = [C_PHASES['forward'], C_PHASES['backward'], C_PHASES['update']]
ipcs = [2.2630, 2.3603, 0.6439]
l1_misses_m = [1438638203 / 1e6, 5228571255 / 1e6, 17530282 / 1e6]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.3))

# 1. Tiempo por fase
bars1 = ax1.bar(fases_t, tiempos, width=0.55, color=colores_t)
ax1.set_title(f'Tiempo por Fase (Total: {tiempo_total:.2f} s)')
ax1.set_ylabel('Tiempo promedio [s]')
ax1.set_ylim(0, max(tiempos) * 1.25)
ax1.xaxis.grid(False)
for bar in bars1:
    yval = bar.get_height()
    pct = (yval / tiempo_total) * 100.0
    ax1.text(bar.get_x() + bar.get_width() / 2, yval + 0.02,
             f'{yval:.3f}s\n({pct:.1f}%)', ha='center', va='bottom',
             fontsize=8.5, fontweight='bold')

# 2. IPC (Instrucciones por Ciclo)
bars2 = ax2.bar(fases_papi, ipcs, width=0.5, color=colores_papi)
ax2.set_title('Eficiencia de Cómputo (IPC)')
ax2.set_ylabel('Instrucciones / Ciclo')
ax2.set_ylim(0, max(ipcs) * 1.22)
ax2.xaxis.grid(False)
for bar in bars2:
    yval = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width() / 2, yval + 0.05,
             f'{yval:.2f}', ha='center', va='bottom',
             fontsize=9, fontweight='bold')

# 3. Fallos de Caché L1 (Millones)
bars3 = ax3.bar(fases_papi, l1_misses_m, width=0.5, color=colores_papi)
ax3.set_title('Fallos de Caché L1 (L1_DCM)')
ax3.set_ylabel('Fallos totales [Millones]')
ax3.set_ylim(0, max(l1_misses_m) * 1.22)
ax3.xaxis.grid(False)
for bar in bars3:
    yval = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width() / 2, yval + 110,
             f'{yval:,.0f}M', ha='center', va='bottom',
             fontsize=9, fontweight='bold')

plt.tight_layout()

plt.savefig('papitest.pdf')
plt.savefig('papitest.png')