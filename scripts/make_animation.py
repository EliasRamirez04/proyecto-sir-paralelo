import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap

seq_frames = np.load('resultados/frames_seq.npy')
par_frames = np.load('resultados/frames_par.npy')

cmap = ListedColormap(['#f0f0f0', '#e63946', '#2a9d8f', '#1d1e22'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
im1 = ax1.imshow(seq_frames[0], cmap=cmap, vmin=0, vmax=3)
im2 = ax2.imshow(par_frames[0], cmap=cmap, vmin=0, vmax=3)

ax1.set_title('Secuencial (1 Core)')
ax2.set_title('Paralelo MPI (8 Cores)')
for ax in (ax1, ax2):
    ax.axis('off')

title = fig.suptitle('Dia 0', fontsize=14)

def update(frame_idx):
    im1.set_data(seq_frames[frame_idx])
    im2.set_data(par_frames[frame_idx])
    title.set_text(f'Evolucion del Brote SIR - Dia {frame_idx * 5}')
    return [im1, im2, title]

ani = animation.FuncAnimation(fig, update, frames=len(seq_frames), interval=80, blit=True)
ani.save('resultados/comparacion_brote.gif', writer='pillow', fps=15)
