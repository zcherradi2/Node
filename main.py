import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors

# --- Configuration ---
POINTS_PER_ROW = 20
RADIATION_RATE = 0.1 
GAMMA = 0.3  # Values < 1 make low values MUCH more visible/vibrant
FRAMES = 200

# 1. Initialize triangular lattice
points = []
for r in range(POINTS_PER_ROW):
    for c in range(POINTS_PER_ROW):
        x = c + (0.5 if r % 2 else 0)
        y = r * (np.sqrt(3) / 2)
        points.append([x, y, 0.0])

points = np.array(points)
coords = points[:, :2]
values = points[:, 2]

# 2. Neighbors
neighbors_list = [
    np.where((np.linalg.norm(coords - coords[i], axis=1) < 1.1) & 
             (np.linalg.norm(coords - coords[i], axis=1) > 0))[0]
    for i in range(len(points))
]

# 3. Initial Energy (Total Sum = 1.0)
values[len(values) // 2] = 1.0

# --- Visualization with Sensitivity ---
fig, ax = plt.subplots(figsize=(8, 8), facecolor='black')
ax.set_facecolor('black')

# PowerNorm(gamma=0.3) makes 0.01 look significantly different from 0.0
norm = mcolors.PowerNorm(gamma=GAMMA, vmin=0, vmax=0.1) 

scat = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=150, 
                  cmap='magma', norm=norm, edgecolors='none')

text = ax.text(0.05, 0.95, '', transform=ax.transAxes, color='white', fontsize=10)
plt.axis('off')

def update(frame):
    global values
    delta = np.zeros_like(values)
    
    for i in range(len(values)):
        if values[i] > 1e-9: # Tiny threshold for performance
            num_neighbors = len(neighbors_list[i])
            amount_to_give = values[i] * RADIATION_RATE
            share = amount_to_give / num_neighbors
            delta[i] -= amount_to_give
            for neighbor_idx in neighbors_list[i]:
                delta[neighbor_idx] += share
                
    values += delta
    scat.set_array(values)
    
    total_sum = np.sum(values)
    text.set_text(f"Total Sum: {total_sum:.4f}\nSensitivity (Gamma): {GAMMA}")
    return scat, text

ani = animation.FuncAnimation(fig, update, frames=FRAMES, interval=30, blit=True)
plt.show()