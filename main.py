import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Configuration ---
GRID_SIZE = 50      # Resolution of the points
DIFFUSION_RATE = 0.2 
FRAMES = 200
INTERVAL = 50       # ms between frames

# Initialize the grid with zeros (0.0)
# We use a 2D array to represent the points
grid = np.zeros((GRID_SIZE, GRID_SIZE))

# Add "Heat Sources" (Points with value 1.0)
# This mimics the bold central triangle in your image
mid = GRID_SIZE // 2
grid[mid-2:mid+2, mid-2:mid+2] = 1.0

# Setup the figure
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(grid, cmap='inferno', interpolation='bilinear', vmin=0, vmax=1)
ax.set_title("Point Radiation Simulation")
plt.axis('off')

def update(frame):
    global grid
    # Create a copy to calculate the next state without interfering with current reads
    next_grid = grid.copy()
    
    # Iterate through discrete points (excluding edges)
    for i in range(1, GRID_SIZE - 1):
        for j in range(1, GRID_SIZE - 1):
            # The "Radiation Rule": Point reads 4 neighbors (Up, Down, Left, Right)
            neighbors_avg = (grid[i+1, j] + grid[i-1, j] + 
                             grid[i, j+1] + grid[i, j-1]) / 4.0
            
            # Update the value based on the difference
            next_grid[i, j] += DIFFUSION_RATE * (neighbors_avg - grid[i, j])
            
    grid = next_grid
    im.set_array(grid)
    return [im]

# Run the animation
ani = animation.FuncAnimation(fig, update, frames=FRAMES, interval=INTERVAL, blit=True)

plt.show()