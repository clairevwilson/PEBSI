"""
Wolverine Glacier meshed by pebsi/io/mesh.py at four element edge
lengths, to show how the 'mesh' distribution changes with point_spacing.
Meshing only (no model run), CPU only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
import sys
import geopandas as gpd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from pebsi.io import mesh

rgi_shp = '/home/claire/Research/RGI/rgi60/01_rgi60_Alaska/01_rgi60_Alaska.shp'
gid = '01.09162'  # Wolverine
spacings = [150, 300, 500, 700]  # m; 300 = defaults.point_spacing, 700 = survey spacing
out_fn = '/home/claire/Research/Figs/wolverine_mesh_element_lengths.png'

polygon, _ = mesh.glacier_polygon(gpd.read_file(rgi_shp), gid)
outline = gpd.GeoSeries([polygon]).scale(1e-3, 1e-3, origin=(0, 0))  # km

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10})
fig, axes = plt.subplots(2, 2, figsize=(6, 7), sharex=True, sharey=True)
for ax, h in zip(axes.flat, spacings):
    nodes, simplices = mesh.mesh_nodes(polygon, h)
    _, _, _, diag = mesh.mesh_polygon(polygon, h)
    ax.triplot(nodes[:, 0] / 1e3, nodes[:, 1] / 1e3, simplices, color='0.5', linewidth=0.3)
    outline.plot(ax=ax, facecolor='none', edgecolor='k', linewidth=0.8)
    ax.set_title(f'{h} m elements ({diag["n_points"]} points)')
    ax.set_aspect('equal')
for ax in axes[1]:
    ax.set_xlabel('Easting (km)')
for ax in axes[:, 0]:
    ax.set_ylabel('Northing (km)')
fig.suptitle('Wolverine Glacier mesh by element edge length')
fig.tight_layout()
fig.savefig(out_fn, dpi=300)
print(f'Saved {out_fn}')
