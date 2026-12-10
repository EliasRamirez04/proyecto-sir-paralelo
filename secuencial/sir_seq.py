from pathlib import Path
import time
import numpy as np

def run_sequential(N=1000, days=365, beta=0.18, gamma=0.07, mu=0.01, seed=42, save_frames=False):
    rng = np.random.default_rng(seed)
    grid = np.zeros((N, N), dtype=np.uint8)
    c = N // 2
    grid[c-2:c+3, c-2:c+3] = 1
    total_infected_cum = int(np.sum(grid == 1))
    history = []
    frames = []
    t0 = time.perf_counter()
    for day in range(days):
        infected = (grid == 1).astype(np.uint8)
        padded = np.pad(infected, 1, mode='constant', constant_values=0)
        neighbors = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:] +
            padded[1:-1, :-2] + padded[1:-1, 2:] +
            padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        )
        rand_vals = rng.random((N, N), dtype=np.float32)
        next_grid = grid.copy()
        s_mask = (grid == 0) & (neighbors > 0)
        p_inf = 1.0 - np.power(1.0 - beta, neighbors[s_mask])
        new_inf_mask = rand_vals[s_mask] < p_inf
        s_indices = np.where(s_mask)
        next_grid[s_indices[0][new_inf_mask], s_indices[1][new_inf_mask]] = 1
        new_infections = int(np.sum(new_inf_mask))
        i_mask = (grid == 1)
        i_rand = rand_vals[i_mask]
        i_indices = np.where(i_mask)
        rec_mask = i_rand < gamma
        dead_mask = (i_rand >= gamma) & (i_rand < (gamma + mu))
        next_grid[i_indices[0][rec_mask], i_indices[1][rec_mask]] = 2
        next_grid[i_indices[0][dead_mask], i_indices[1][dead_mask]] = 3
        grid = next_grid
        total_infected_cum += new_infections
        removed = int(np.sum(rec_mask) + np.sum(dead_mask))
        r_eff = new_infections / removed if removed > 0 else 0.0
        history.append((day, total_infected_cum, int(np.sum(grid == 1)), r_eff))
        if save_frames and day % 5 == 0:
            frames.append(grid.copy())
    elapsed = time.perf_counter() - t0
    print(f'[SEQ] N={N}, Dias={days}, Tiempo={elapsed:.4f}s, Infectados Acum={total_infected_cum}')
    if save_frames:
        Path('resultados').mkdir(parents=True, exist_ok=True)
        np.save('resultados/frames_seq.npy', np.array(frames))
    return elapsed, history

if __name__ == '__main__':
    run_sequential(N=10, days=15)
    run_sequential(N=1000, days=365, save_frames=True)
