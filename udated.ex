# -------------------------------------------------------------
# Teramount Nano Print Engineer Home Task - 3D Modeling Script
# Description: Builds a 3D structure with a house and a box,
#              exports an STL file, creates a top-view projection,
#              generates metadata (with corners) and a distance plot image,
#              but saves CSV only with metadata (no distance data).
# -------------------------------------------------------------

# Install required packages in Google Colab
!pip install -q cadquery trimesh rtree matplotlib pandas

# -------------------------------------------------------------
# Import Libraries
# -------------------------------------------------------------
import cadquery as cq
from cadquery import exporters
import trimesh, numpy as np, pandas as pd, matplotlib.pyplot as plt
from google.colab import files

# -------------------------------------------------------------
# USER INPUT
# -------------------------------------------------------------
# Get house width, depth, height from user input
w, d, h = map(float, input("Enter house base dimensions (width depth height): ").replace(',', ' ').split())

# -------------------------------------------------------------
# DERIVED DIMENSIONS
# -------------------------------------------------------------
roof_h = 0.5 * h                  # roof height
roof_d = 1.5 * d                 # roof depth
roof_oh = 0.25 * w               # roof overhang
roof_w = w + 2 * roof_oh         # full roof width

box_w = 0.25 * w
box_d = 0.25 * w
box_h = 2 * h

# -------------------------------------------------------------
# 3D MODEL CONSTRUCTION
# -------------------------------------------------------------
# House base box centered on (w/2, d/2, h/2)
house_base = cq.Workplane("XY").box(w, d, h).translate((w / 2, d / 2, h / 2))

# Roof: triangular cross-section extruded along depth
roof = (
    cq.Workplane("XZ")
    .polyline([(-roof_w / 2, 0), (roof_w / 2, 0), (0, roof_h)])
    .close()
    .extrude(roof_d)
    .translate((w / 2, d + d / 4, h))
)

# Box placed to the right of house on XY plane, starting from y=0
box = (
    cq.Workplane("XY")
    .box(box_w, box_d, box_h)
    .translate((2 * w + box_w / 2, box_d / 2, box_h / 2))
)

# Combine all parts into one scene
scene = cq.Compound.makeCompound([house_base.val(), roof.val(), box.val()])

# -------------------------------------------------------------
# EXPORT STL FILE
# -------------------------------------------------------------
stl_file = "3D_house_and_box.stl"
exporters.export(scene, stl_file)
print(f"✅ STL saved as: {stl_file}")

# -------------------------------------------------------------
# CREATE 2D Z-PROJECTION (Top View)
# -------------------------------------------------------------
mesh = trimesh.load_mesh(stl_file)

grid_size = 400
xmin, ymin, _ = mesh.bounds[0]
xmax, ymax, zmax = mesh.bounds[1]
xi = np.linspace(xmin, xmax, grid_size)
yi = np.linspace(ymin, ymax, grid_size)
X, Y = np.meshgrid(xi, yi)
Z = np.zeros_like(X)

# Cast rays from above to find max Z at each (X,Y)
origins = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, zmax + 10)))
directions = np.tile([0, 0, -1], (X.size, 1))
locs, idx_rays, _ = mesh.ray.intersects_location(origins, directions)

for loc, idx in zip(locs, idx_rays):
    iy, ix = divmod(idx, grid_size)
    Z[iy, ix] = max(Z[iy, ix], loc[2])

# Plot topography
plt.figure(figsize=(6, 6))
plt.imshow(Z, origin="lower", extent=(xmin, xmax, ymin, ymax), cmap="viridis")
plt.colorbar(label="Z Height")
plt.title("Topography (Z Projection)")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.savefig("Topography.png", dpi=300)
print("✅ Topography saved as: Topography.png")

# -------------------------------------------------------------
# METADATA (with full corners, no distance data)
# -------------------------------------------------------------
house = dict(
    Element="House",
    position_x=w / 2,
    position_y=d / 2,
    position_z=h / 2 + roof_h / 2,
    xmin=-roof_oh,
    xmax=w + roof_oh,
    ymin=-0.25 * d,
    ymax=d + 0.25 * d,
    zmin=0,
    zmax=h + roof_h,
    width=roof_w,
    depth=roof_d,
    height=h + roof_h,
    corners=[
        (0, 0, 0), (0, 0, h), (0, d, 0), (0, d, h),
        (w, 0, 0), (w, 0, h), (w, d, 0), (w, d, h),
        (-roof_oh, -roof_oh, h), (-roof_oh, -roof_oh, h + roof_h),
        (-roof_oh, d + roof_oh, h), (-roof_oh, d + roof_oh, h + roof_h),
        (w + roof_oh, -roof_oh, h), (w + roof_oh, -roof_oh, h + roof_h),
        (w + roof_oh, d + roof_oh, h), (w + roof_oh, d + roof_oh, h + roof_h)
    ]
)

box_meta = dict(
    Element="Box",
    position_x=2 * w + box_w / 2,
    position_y=box_d / 2,
    position_z=box_h / 2,
    xmin=2 * w,
    xmax=2 * w + box_w,
    ymin=0,
    ymax=box_d,
    zmin=0,
    zmax=box_h,
    width=box_w,
    depth=box_d,
    height=box_h,
    corners=[
        (2 * w, 0, 0), (2 * w, 0, box_h),
        (2 * w, box_d, 0), (2 * w, box_d, box_h),
        (2 * w + box_w, 0, 0), (2 * w + box_w, 0, box_h),
        (2 * w + box_w, box_d, 0), (2 * w + box_w, box_d, box_h)
    ]
)

# -------------------------------------------------------------
# DISTANCE VS HEIGHT PLOT (kept for image only)
# -------------------------------------------------------------
slope = ((w / 2) - (w + roof_oh)) / roof_h
z_vals = np.linspace(0, h + roof_h, 500)
distances = []

for z in z_vals:
    if z <= h:
        x_house = w
    else:
        x_house = w - roof_oh - slope * (z - h)
    distances.append(x_house)

plt.figure(figsize=(7, 4))
plt.plot(z_vals, distances, color="teal", linewidth=2)
plt.xlabel("Z Height of the house")
plt.ylabel("X Distance (Box - House)")
plt.title("Distance Between Box and House")
plt.grid(True)
plt.tight_layout()
plt.savefig("distance_vs_height.png", dpi=300)
print("✅ Distance vs Height figure saved as: distance_vs_height.png")

# -------------------------------------------------------------
# SAVE METADATA TO CSV (no distance data)
# -------------------------------------------------------------
df_meta = pd.DataFrame([house, box_meta])
csv_file = "positions_of_elements.csv"
df_meta.to_csv(csv_file, index=False)
print(f"✅ CSV saved as: {csv_file}")

# -------------------------------------------------------------
# DOWNLOAD RESULTS
# -------------------------------------------------------------
for f in ("3D_house_and_box.stl", "Topography.png", "distance_vs_height.png", "positions_of_elements.csv"):
    files.download(f)
