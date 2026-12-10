import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('resultados/tiempos_scaling.csv')
t1 = df.loc[df['cores'] == 1, 'tiempo_seg'].values[0]
df['speedup'] = t1 / df['tiempo_seg']
df['eficiencia'] = df['speedup'] / df['cores']
df.to_csv('resultados/tiempos_scaling.csv', index=False)

plt.figure(figsize=(8, 5))
plt.plot(df['cores'], df['speedup'], 'o-', label='Speed-up Real (MPI)', linewidth=2)
plt.plot(df['cores'], df['cores'], '--', color='gray', label='Speed-up Ideal (Lineal)')
plt.title('Strong Scaling: Simulacion SIR 1000x1000 (365 dias)')
plt.xlabel('Numero de Cores (P)')
plt.ylabel('Speed-up (T1 / Tp)')
plt.xticks([1, 2, 4, 8])
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.savefig('resultados/grafica_speedup.png', dpi=300)
