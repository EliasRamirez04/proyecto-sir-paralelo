# Simulacion 2D SIR/SIRD en Grilla: Secuencial vs. Paralelo (MPI)

## Estructura del proyecto
- secuencial/sir_seq.py: Implementacion secuencial en NumPy.
- paralelo/sir_mpi.py: Implementacion paralela con mpi4py (descomposicion por filas, ghost cells con Sendrecv y reduccion con Allreduce).
- scripts/run_scaling.py: Automatizacion de pruebas de strong scaling (1, 2, 4 y 8 procesos).
- scripts/plot_speedup.py: Calculo de speed-up y eficiencia y generacion de resultados/grafica_speedup.png.
- scripts/make_animation.py: Generacion de resultados/comparacion_brote.gif.
- resultados/: Metricas (tiempos_scaling.csv), cuadros (frames_seq.npy, frames_par.npy), grafica y animacion.

## Ejecucion en Windows PowerShell (venv activo)
1. Simulacion secuencial: python secuencial\sir_seq.py
2. Pruebas de strong scaling (1, 2, 4 y 8 cores): python scripts\run_scaling.py
3. Grafica de speed-up y animacion: python scripts\plot_speedup.py y python scripts\make_animation.py

## Resultados de Strong Scaling (Grilla 1000x1000, 365 dias)
| Cores (P) | Tiempo (s) | Speed-up (T1/Tp) | Eficiencia (Sp/P) | Infectados Acum. |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 4.0679 | 1.00x | 100.00% | 202,255 |
| 2 | 2.2763 | 1.79x | 89.35% | 204,050 |
| 4 | 1.2021 | 3.38x | 84.60% | 198,948 |
| 8 | 0.9663 | 4.21x | 52.62% | 202,859 |
