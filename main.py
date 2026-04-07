import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Configuration ---
POINTS_PER_ROW = 15
# Total energy to "radiate" per step (must be < 1 to stay stable)
RADIATION_RATE = 0.1 
FRAMES = 150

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

# 2. Pre-calculate neighbors (Triangular connectivity)
neighbors_list = []
for i in range(len(points)):
    dists = np.linalg.norm(coords - coords[i], axis=1)
    # Each interior point has 6 neighbors in a triangular lattice
    indices = np.where((dists < 1.1) & (dists > 0))[0]
    neighbors_list.append(indices)

# 3. Set Initial Energy (Total Sum = 1.0)
values[len(values) // 2] = 1.0

# Setup Visualization
fig, ax = plt.subplots(figsize=(7, 7))
scat = ax.scatter(coords[:, 0], coords[:, 1], c=values, s=200, 
                  cmap='hot', edgecolors='gray', vmin=0, vmax=0.3)
text = ax.text(0.05, 0.95, '', transform=ax.transAxes, color='white')
ax.set_facecolor('#222')
plt.axis('off')

def update(frame):
    global values
    # Create a delta array to store changes
    delta = np.zeros_like(values)
    
    for i in range(len(values)):
        if values[i] > 0:
            num_neighbors = len(neighbors_list[i])
            # Each point "radiates" a fraction of its value shared among neighbors
            amount_to_give = values[i] * RADIATION_RATE
            share = amount_to_give / num_neighbors
            
            # Point i loses energy
            delta[i] -= amount_to_give
            # Neighbors gain that exact energy
            for neighbor_idx in neighbors_list[i]:
                delta[neighbor_idx] += share
                
    values += delta
    scat.set_array(values)
    
    # Display the total sum to prove conservation
    total_sum = np.sum(values)
    text.set_text(f"Total Sum: {total_sum:.4f}")
    return scat, text

ani = animation.FuncAnimation(fig, update, frames=FRAMES, interval=50, blit=True)
plt.show()