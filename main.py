import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors

# --- Configuration ---
W, H = 20, 20  # Width and Height of the boundary
RADIATION_RATE = 0.1 
GAMMA = 0.3
DOT_SIZE = 50

# 1. Create points exactly like before
points = []
for r in range(H):
    for c in range(W):
        x = c + (0.5 if r % 2 else 0)
        y = r * (np.sqrt(3) / 2)
        points.append([x, y, 0.0])

points = np.array(points)
coords = points[:, :2]
values = points[:, 2]
values[len(values) // 2] = 1.0

# 2. THE SPECIFIC CHANGE: Non-Euclidean Neighbor Search
neighbors_list = []
max_w = W
max_h = H * (np.sqrt(3) / 2)

for i in range(len(points)):
    # Calculate distance including "Wrap Around"
    dx = np.abs(coords[:, 0] - coords[i, 0])
    dy = np.abs(coords[:, 1] - coords[i, 1])
    
    # If distance is more than half the map, the "shortcut" across the edge is shorter
    dx = np.minimum(dx, max_w - dx)
    dy = np.minimum(dy, max_h - dy)
    
    dist = np.sqrt(dx**2 + dy**2)
    
    # Connect points that are close by (including across edges)
    indices = np.where((dist < 1.1) & (dist > 0))[0]
    neighbors_list.append(indices)

# --- The rest of the code stays exactly the same ---
fig, ax = plt.subplots(figsize=(7, 7), facecolor='black')
norm = mcolors.PowerNorm(gamma=GAMMA, vmin=0, vmax=0.05)
scat = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=DOT_SIZE, cmap='magma', norm=norm)
plt.axis('off')

def update(frame):
    global values
    delta = np.zeros_like(values)
    for i in range(len(values)):
        if values[i] > 1e-6:
            share = (values[i] * RADIATION_RATE) / len(neighbors_list[i])
            delta[i] -= values[i] * RADIATION_RATE
            for n_idx in neighbors_list[i]:
                delta[n_idx] += share
    values += delta
    scat.set_array(values)
    return [scat]

ani = animation.FuncAnimation(fig, update, frames=200, interval=30, blit=True)
plt.show()