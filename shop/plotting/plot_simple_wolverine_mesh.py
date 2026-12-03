"""
The 10-sided synthetic Wolverine (shop/preprocessing/simple_wolverine_polygon.py)
meshed by pebsi/io/mesh.py at 700 m elements. Meshing only, CPU only.
Display only: element edges are cropped to the outline, and any cell under
min_cell_frac of a full element loses its longest interior edge, merging it
into its neighbor. The PEBSI points are unchanged.
Also draws the outline alone, and the same mesh with each cell colored by
made-up (mock) elevation, albedo, shading and wind redistribution, each the
mean of a smooth mock field over the cell. Shape only: no axes or labels.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
import sys
import numpy as np
import geopandas as gpd
import shapely
from shapely.ops import polygonize, unary_union
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from pebsi.io import mesh

poly_fn = '/home/claire/Research/data/outlines/wolverine_simple.geojson'
h = 700  # m
min_cell_frac = 0.2  # of an equilateral element's area
fig_dir = '/home/claire/Research/Figs/'

gdf = gpd.read_file(poly_fn)
polygon = gdf.to_crs(mesh.get_metric_crs(gdf)).geometry.iloc[0]
nodes, simplices = mesh.mesh_nodes(polygon, h)
_, _, _, diag = mesh.mesh_polygon(polygon, h)
print(f'{diag["n_points"]} points, achieved spacing {diag["spacing"]:.0f} m, '
      f'min angle {diag["min_angle"]:.0f} deg')

# unique element edges, cropped to the outline; edges along the outline are left to the outline itself
pairs = np.unique(np.sort(np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]]), axis=1),
                  axis=0)
along_outline = polygon.boundary.buffer(1)
edges = [shapely.LineString(nodes[p]) for p in pairs]
edges = [e.intersection(polygon) for e in edges if not e.within(along_outline)]
edges = [e for e in edges if e.length > 0]

# merge tiny cells into a neighbor by dropping their longest interior edge
min_area = min_cell_frac * np.sqrt(3) / 4 * h ** 2
while True:
    cells = list(polygonize(unary_union(edges + [polygon.boundary])))
    tiny = [c for c in cells if c.area < min_area]
    if not tiny:
        break
    cell = min(tiny, key=lambda c: c.area)
    border = cell.boundary.buffer(1)  # 1 m, so floating point doesn't hide a shared edge
    shared = [e.intersection(border).length for e in edges]
    edges.pop(int(np.argmax(shared)))
print(f'{len(cells)} cells drawn')
segments = [np.asarray(part.coords) / 1e3 for e in edges for part in getattr(e, 'geoms', [e])]
cell_verts = [np.asarray(c.exterior.coords) / 1e3 for c in cells]

# ===================== MOCK FIELDS (made up, 20 m grid) =====================
res = 20
x0, y0, x1, y1 = polygon.bounds
X, Y = np.meshgrid(np.arange(x0, x1 + res, res), np.arange(y0, y1 + res, res))
yn = (Y - y0) / (y1 - y0)  # 0 at the terminus, 1 at the top
rng = np.random.default_rng(0)


def noise(scale):
    """Smooth unit-variance noise with features of about scale meters."""
    n = gaussian_filter(rng.standard_normal(X.shape), scale / res)
    return n / n.std()


def distance_to_outline(azimuth, max_dist=2000, step=40):
    """Distance from each grid point to the outline looking toward azimuth (degrees clockwise from north)."""
    dx, dy = np.sin(np.deg2rad(azimuth)), np.cos(np.deg2rad(azimuth))
    dist = np.full(X.shape, float(max_dist))
    for d in np.arange(step, max_dist, step)[::-1]:
        dist[~shapely.contains_xy(polygon, X + d * dx, Y + d * dy)] = d
    return dist


cell_masks = [shapely.contains_xy(c, X, Y) for c in cells]


def per_cell(field):
    """Mean of a gridded field over each drawn cell."""
    return np.array([field[m].mean() for m in cell_masks])


elevation = per_cell(400 + 1200 * yn + 40 * noise(400))
albedo = per_cell(0.3 + 0.1 * yn + 0.45 / (1 + np.exp(-(yn - 0.5) / 0.04)) + 0.03 * noise(200))
noise(500)  # unused draw, keeps the random stream so the wind field below is unchanged
# low sun from the ESE: every cell touching a margin that faces it is in the ridge's shadow
sun = np.array([np.sin(np.deg2rad(110)), np.cos(np.deg2rad(110))])
ring = np.asarray(polygon.exterior.coords)
walls = []
for a, b in zip(ring[:-1], ring[1:]):
    normal = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)
    if polygon.contains(shapely.Point((a + b) / 2 + 10 * normal)):
        normal = -normal  # point it outward
    if normal @ sun > 0.3:
        walls.append(shapely.LineString([a, b]))
walls = shapely.MultiLineString(walls).buffer(1)
shadow = np.array([c.intersects(walls) for c in cells])
wind = per_cell(np.exp(-distance_to_outline(60) / 400) - 0.2 + 0.3 * noise(300))  # wind from the ENE
wind_lim = np.abs(wind).max()
print(f'{shadow.sum()} of {len(cells)} cells shaded')

# ===================== PLOT =====================
outline = np.asarray(polygon.exterior.coords) / 1e3


def plot(fn, values=None, mesh_lines=True, cmap=None, vmin=None, vmax=None, fill=None):
    fig, ax = plt.subplots(figsize=(4, 4))
    if fill is not None:
        ax.fill(outline[:, 0], outline[:, 1], color=fill, linewidth=0)
    if values is not None:
        cells_pc = PolyCollection(cell_verts, cmap=cmap, edgecolors='none')
        cells_pc.set_array(values)
        cells_pc.set_clim(vmin, vmax)
        ax.add_collection(cells_pc)
    if mesh_lines:
        color, width = ('0.5', 0.5) if values is None else ('k', 0.4)
        ax.add_collection(LineCollection(segments, colors=color, linewidths=width))
    ax.plot(outline[:, 0], outline[:, 1], color='k', linewidth=1.0)
    ax.set_aspect('equal')
    ax.set_axis_off()
    fig.savefig(fig_dir + fn, dpi=300, bbox_inches='tight', pad_inches=0.02, transparent=True)
    plt.close(fig)
    print(f'Saved {fig_dir + fn}')


plot('wolverine_simple_mesh_700m.png', fill='white')
plot('wolverine_simple_outline.png', mesh_lines=False)
plot('wolverine_simple_mesh_elevation.png', elevation,
     cmap=ListedColormap(plt.cm.gist_earth(np.linspace(0.38, 1.0, 256))))
plot('wolverine_simple_mesh_albedo.png', albedo, cmap='gray', vmin=0, vmax=1)
plot('wolverine_simple_mesh_shading.png', shadow.astype(float), cmap=ListedColormap(['0.92', '0.45']), vmin=0, vmax=1)
plot('wolverine_simple_mesh_wind.png', wind, cmap='RdBu', vmin=-wind_lim, vmax=wind_lim)
