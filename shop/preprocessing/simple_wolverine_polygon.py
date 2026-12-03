"""
A simplified Wolverine Glacier: the RGI outline's exterior ring
(nunataks dropped) closed to fill narrow inlets, then simplified to
~10 sides, saved as GeoJSON and plotted against the true outline.
"""
import os
import sys
import geopandas as gpd
import shapely
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from pebsi.io import mesh

rgi_shp = '/home/claire/Research/RGI/rgi60/01_rgi60_Alaska/01_rgi60_Alaska.shp'
gid = '01.09162'  # Wolverine
closing = 300  # m; buffer out then in, fills inlets narrower than ~2x this
tolerance = 400  # m; gives 10 sides
out_poly = '/home/claire/Research/data/outlines/wolverine_simple.geojson'
out_fig = '/home/claire/Research/Figs/wolverine_simple_polygon.png'

polygon, crs = mesh.glacier_polygon(gpd.read_file(rgi_shp), gid)
closed = shapely.Polygon(polygon.exterior).buffer(closing).buffer(-closing)
simple = closed.simplify(tolerance, preserve_topology=True)
n_sides = len(simple.exterior.coords) - 1
print(f'{n_sides} sides, {simple.area / 1e6:.2f} km2 '
      f'({simple.area / polygon.area:.0%} of RGI {polygon.area / 1e6:.2f} km2)')

gpd.GeoDataFrame({'name': ['wolverine_simple']}, geometry=[simple], crs=crs).to_crs(epsg=4326).to_file(out_poly)

km = dict(xfact=1e-3, yfact=1e-3, origin=(0, 0))
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10})
fig, ax = plt.subplots(figsize=(4, 4))
gpd.GeoSeries([polygon]).scale(**km).plot(ax=ax, facecolor='none', edgecolor='0.6', linewidth=0.8)
gpd.GeoSeries([simple]).scale(**km).plot(ax=ax, facecolor='none', edgecolor='k', linewidth=1.2)
x, y = simple.exterior.xy
ax.plot([v / 1e3 for v in x], [v / 1e3 for v in y], 'ko', markersize=3)
ax.plot([], [], color='0.6', label='RGI outline')
ax.plot([], [], 'k-o', markersize=3, label='Simplified')
ax.legend(loc='lower right')
ax.set_aspect('equal')
ax.set_xlabel('Easting (km)')
ax.set_ylabel('Northing (km)')
ax.set_title(f'Simplified Wolverine Glacier ({n_sides} sides)')
fig.tight_layout()
fig.savefig(out_fig, dpi=300)
print(f'Saved {out_poly}\nSaved {out_fig}')
