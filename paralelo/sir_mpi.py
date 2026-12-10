from pathlib import Path
from pathlib import Path
import sys
import numpy as np
from mpi4py import MPI

def run_parallel(N=1000, days=365, beta=0.18, gamma=0.07, mu=0.01, seed=42, save_frames=False):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    base_rows = N // size
    rem = N % size
    local_rows = base_rows + (1 if rank < rem else 0)
    start_row = rank * base_rows + min(rank, rem)

    rng = np.random.default_rng(seed + rank)
    local_grid = np.zeros((local_rows + 2, N), dtype=np.uint8)

    c = N // 2
    for r in range(c - 2, c + 3):
        if start_row <= r < start_row + local_rows:
            local_idx = (r - start_row) + 1
            local_grid[local_idx, c - 2:c + 3] = 1

    local_inf_init = int(np.sum(local_grid[1:-1] == 1))
    total_infected_cum = comm.allreduce(local_inf_init, op=MPI.SUM)

    up_rank = rank - 1 if rank > 0 else MPI.PROC_NULL
    down_rank = rank + 1 if rank < size - 1 else MPI.PROC_NULL

    frames = []
    comm.Barrier()
    t0 = MPI.Wtime()

    for day in range(days):
        comm.Sendrecv(sendbuf=local_grid[1, :], dest=up_rank, sendtag=0, recvbuf=local_grid[-1, :], source=down_rank, recvtag=0)
        comm.Sendrecv(sendbuf=local_grid[-2, :], dest=down_rank, sendtag=1, recvbuf=local_grid[0, :], source=up_rank, recvtag=1)

        inf_padded = np.pad((local_grid == 1).astype(np.uint8), ((0, 0), (1, 1)), mode='constant')
        neighbors = (
            inf_padded[:-2, :-2] + inf_padded[:-2, 1:-1] + inf_padded[:-2, 2:] +
            inf_padded[1:-1, :-2] + inf_padded[1:-1, 2:] +
            inf_padded[2:, :-2] + inf_padded[2:, 1:-1] + inf_padded[2:, 2:]
        )

        interior = local_grid[1:-1, :]
        next_interior = interior.copy()
        rand_vals = rng.random((local_rows, N), dtype=np.float32)

        s_mask = (interior == 0) & (neighbors > 0)
        p_inf = 1.0 - np.power(1.0 - beta, neighbors[s_mask])
        new_inf_mask = rand_vals[s_mask] < p_inf
        s_idx = np.where(s_mask)
        next_interior[s_idx[0][new_inf_mask], s_idx[1][new_inf_mask]] = 1
        local_new_inf = int(np.sum(new_inf_mask))

        i_mask = (interior == 1)
        i_rand = rand_vals[i_mask]
        i_idx = np.where(i_mask)
        rec_mask = i_rand < gamma
        dead_mask = (i_rand >= gamma) & (i_rand < (gamma + mu))
        next_interior[i_idx[0][rec_mask], i_idx[1][rec_mask]] = 2
        next_interior[i_idx[0][dead_mask], i_idx[1][dead_mask]] = 3
        local_removed = int(np.sum(rec_mask) + np.sum(dead_mask))

        local_grid[1:-1, :] = next_interior

        local_stats = np.array([local_new_inf, local_removed], dtype=np.int64)
        global_stats = np.zeros(2, dtype=np.int64)
        comm.Allreduce(local_stats, global_stats, op=MPI.SUM)

        total_infected_cum += int(global_stats[0])

        if save_frames and day % 5 == 0:
            full_grid = comm.gather(local_grid[1:-1, :], root=0)
            if rank == 0:
                frames.append(np.vstack(full_grid))

    comm.Barrier()
    elapsed = MPI.Wtime() - t0

    if rank == 0:
        print(f'[MPI-{size}] N={N}, Dias={days}, Tiempo={elapsed:.4f}s, Infectados Acum={total_infected_cum}')
        Path('resultados').mkdir(parents=True, exist_ok=True)
        with open('resultados/tiempos_scaling.csv', 'a', encoding='utf-8') as f:
            f.write(f'{size},{elapsed:.6f},{total_infected_cum}\n')
        if save_frames:
            np.save('resultados/frames_par.npy', np.array(frames))

if __name__ == '__main__':
    run_parallel(N=1000, days=365, save_frames=('--save' in sys.argv))
