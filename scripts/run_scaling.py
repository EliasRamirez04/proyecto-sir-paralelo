import subprocess
from pathlib import Path

Path('resultados').mkdir(parents=True, exist_ok=True)
csv_path = Path('resultados/tiempos_scaling.csv')
csv_path.write_text('cores,tiempo_seg,infectados_acum\n', encoding='utf-8')

for p in [1, 2, 4, 8]:
    print(f'--- Ejecutando con {p} core(s) ---')
    cmd = ['mpiexec', '-n', str(p), 'python', 'paralelo/sir_mpi.py']
    if p == 8:
        cmd.append('--save')
    subprocess.run(cmd, check=True)
