"""Independent geospatial reconstruction from cleaned layers.

Optional module. The synthetic demonstration uses no source data. The function
reconstruct accepts already harmonised feature geometries, not directory records.
See SPATIAL_METHODS.md. Neither the example nor reconstruction writes coordinates.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

METRIC = 32649
AREA = 6933
WALKABLE = {"footway", "path", "pedestrian", "steps", "living_street", "service", "track"}


def raster_grid(bands, affine):
    """Bands in native north-to-south order, last axis = 60-64, 65+."""
    a, b, c, d, e, f = affine
    assert a > 0 and e < 0 and b == d == 0
    height, width, nb = bands.shape
    assert nb == 2
    counts = np.asarray(bands, dtype=float)[::-1].copy()
    valid = np.isfinite(counts).all(axis=2)
    assert np.all(counts[valid] >= 0)
    lon = c + a * np.arange(width + 1)
    lat = f + e * np.arange(height, -1, -1)
    convert = Transformer.from_crs(4326, AREA, always_xy=True)
    x = convert.transform(lon, np.full(lon.size, lat.mean()))[0]
    y = convert.transform(np.full(lat.size, lon.mean()), lat)[1]
    return x, y, counts, valid


def intersect(zones, bands, affine):
    """Allocate raster counts to disjoint polygons. Report no-data area separately."""
    assert zones.crs.to_epsg() == METRIC and zones.circle.is_unique
    x, y, mass, valid = raster_grid(bands, affine)
    geom = zones.geometry.segmentize(50).to_crs(AREA).make_valid()
    frames = []
    missing = 0.0
    for code, polygon in zip(zones.circle, geom):
        left, bottom, right, top = polygon.bounds
        assert x[0] <= left < right <= x[-1] and y[0] <= bottom < top <= y[-1]
        r, c = np.meshgrid(
            np.arange(y.searchsorted(bottom, side="right") - 1, y.searchsorted(top)),
            np.arange(x.searchsorted(left, side="right") - 1, x.searchsorted(right)),
            indexing="ij",
        )
        r, c = r.ravel(), c.ravel()
        cells = shapely.box(x[c], y[r], x[c + 1], y[r + 1])
        pieces = shapely.intersection(cells, polygon)
        areas = shapely.area(pieces)
        missing += areas[~valid[r, c]].sum()
        pop = mass[r, c].sum(axis=1)
        keep = valid[r, c] & (areas > 0) & (pop > 0)
        if not keep.any():
            continue
        parts, owner = shapely.get_parts(pieces[keep], return_index=True)
        order = np.argsort(-shapely.area(parts), kind="stable")
        _, first = np.unique(owner[order], return_index=True)
        pts = shapely.point_on_surface(parts[order[first]])
        cell_area = shapely.area(cells[keep])
        fraction = areas[keep] / cell_area
        frames.append(
            pd.DataFrame(
                dict(
                    circle=code,
                    crop_row=valid.shape[0] - 1 - r[keep],
                    crop_col=c[keep],
                    weight=pop[keep] * areas[keep] / cell_area,
                    age65=mass[r[keep], c[keep], 1] * fraction,
                    cell_area=cell_area,
                    fraction=fraction,
                    geometry=pts,
                )
            )
        )
    origins = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=AREA).to_crs(METRIC)
    assert origins.groupby(["crop_row", "crop_col"]).fraction.sum().max() < 1.001
    return origins, float(missing)


@dataclass
class Connections:
    segment: np.ndarray
    along: np.ndarray
    rest: np.ndarray
    connector: np.ndarray
    leave_u: np.ndarray
    leave_v: np.ndarray


class Router:
    """Directed endpoint routing. Road rows must be in the original source order."""

    def __init__(self, streets):
        assert streets.crs.to_epsg() == METRIC
        self.edges = streets.reset_index(drop=True)
        uv = self.edges[["u", "v"]].to_numpy()
        labels = np.unique(uv)
        self.u, self.v = np.searchsorted(labels, uv).T
        self.length = self.edges.length_m.to_numpy()
        assert (self.length > 0).all()
        assert np.allclose(self.length, self.edges.geometry.length, rtol=0, atol=0.0001)
        self.forward = (self.edges.direction != "-1").to_numpy()
        self.reverse = (~self.edges.direction.isin(["yes", "1", "true"])).to_numpy()
        a, b = self.forward, self.reverse
        entries = pd.DataFrame(
            dict(
                src=np.r_[self.v[a], self.u[b]],
                dst=np.r_[self.u[a], self.v[b]],
                cost=np.r_[self.length[a], self.length[b]],
            )
        )
        arcs = entries.groupby(["src", "dst"], as_index=False).cost.min()
        self.graph = csr_matrix((arcs.cost, (arcs.src, arcs.dst)), shape=(len(labels), len(labels)))
        suitable = self.edges.highway.isin(WALKABLE).to_numpy()
        ends = self.edges.geometry.array[suitable]
        ix = np.r_[self.u[suitable], self.v[suitable]]
        self.nodes, keep = np.unique(ix, return_index=True)
        self.locations = gpd.GeoSeries(
            np.concatenate([shapely.get_point(ends, 0), shapely.get_point(ends, -1)])[keep],
            crs=METRIC,
        )

    def connect(self, points):
        ids, features = self.edges.sindex.nearest(points, return_all=True)
        seg = np.full(len(points), len(self.edges), dtype=int)
        np.minimum.at(seg, ids, features)
        assert seg.max() < len(self.edges)
        parent = self.edges.geometry.array[seg]
        at = shapely.line_locate_point(parent, points)
        end = self.length[seg] - at
        link = np.maximum(1.0e-6, shapely.distance(points, parent))
        u = np.where(self.reverse[seg] | (at < 1.0e-7), at, np.inf)
        v = np.where(self.forward[seg] | (end < 1.0e-7), end, np.inf)
        return Connections(seg, at, end, link, u, v)

    def to_nodes(self, origins, nodes, budget):
        """Distance to any eligible vertex, including the origin connector."""
        dist = dijkstra(self.graph, directed=True, indices=nodes, limit=budget, min_only=True)
        seg = origins.segment
        val = origins.connector + np.minimum(
            origins.leave_u + dist[self.u[seg]], origins.leave_v + dist[self.v[seg]]
        )
        return np.where(val <= budget, val, np.inf)

    def to_points(self, homes, base, points, budget):
        """Compute sparse OD pairs within the straight-line budget. Check direction
        at both ends, including a direct move along the same parent segment.
        """
        access = self.connect(points)
        pairs = cKDTree(shapely.get_coordinates(points)).sparse_distance_matrix(
            cKDTree(shapely.get_coordinates(homes)), budget, output_type="coo_matrix"
        )
        frame = (
            pd.DataFrame(dict(site=pairs.row, origin=pairs.col, air=pairs.data))
            .sort_values(["site", "origin"])
            .reset_index(drop=True)
        )
        result = np.full(len(frame), np.inf)
        for j, group in frame.groupby("site"):
            i = group.origin.to_numpy()
            segment = access.segment[j]
            source = base.segment[i]
            da, db = dijkstra(
                self.graph, directed=True, indices=[self.u[segment], self.v[segment]], limit=budget
            )
            # Cost of arriving at the destination from either endpoint.
            ucost = access.along[j] if self.forward[segment] or access.along[j] < 1.0e-7 else np.inf
            vcost = access.rest[j] if self.reverse[segment] or access.rest[j] < 1.0e-7 else np.inf
            via_u = np.minimum(da[self.u[source]] + ucost, db[self.u[source]] + vcost)
            via_v = np.minimum(da[self.v[source]] + ucost, db[self.v[source]] + vcost)
            road = np.minimum(via_u + base.leave_u[i], via_v + base.leave_v[i])
            change = access.along[j] - base.along[i]
            same = (segment == source) & (
                ((change >= 0) & self.forward[segment])
                | ((change <= 0) & self.reverse[segment])
                | (np.abs(change) < 1.0e-8)
            )
            road[same] = np.minimum(road[same], np.abs(change[same]))
            result[group.index] = road + base.connector[i] + access.connector[j]
        assert (result + 0.0001 >= frame.air).all()
        frame["walk"] = np.where(result <= budget, result, np.inf)
        return frame

    def nearest(self, homes, base, features, budget, parks=False):
        vertices = set()
        points = []
        for shape in features:
            if parks and shape.geom_type in ("Polygon", "MultiPolygon"):
                hits = self.locations.sindex.query(shape, predicate="intersects")
                if len(hits):
                    vertices.update(self.nodes[hits])
                    continue
            points.append(shape.representative_point())
        distance = np.full(len(homes), np.inf)
        if points:
            candidates = self.to_points(homes, base, np.array(points, dtype=object), budget)
            np.minimum.at(distance, candidates.origin, candidates.walk)
        if vertices:
            distance = np.minimum(distance, self.to_nodes(base, sorted(vertices), budget))
        return distance


def strings(i, j, n):
    """One space-separated, ascending, zero-based index list per origin."""
    entries = csr_matrix((np.ones(len(i), bool), (i, j)), shape=(n, int(np.max(j, initial=0)) + 1))
    entries.sort_indices()
    return [
        " ".join(map(str, entries.indices[a:b])) for a, b in zip(entries.indptr, entries.indptr[1:])
    ]


def make_profiles(origins, indicators, links, radius):
    data = pd.DataFrame(dict(circle=origins.circle))
    for k in ["care", "day", "park"]:
        data[k] = (indicators[k] <= radius).astype(int)
    data["meal"] = 0
    for column, dist in [("foot", "walk"), ("air", "air")]:
        x = links[links[dist] <= radius]
        data[column] = strings(x.origin.to_numpy(), x.site.to_numpy(), len(origins))
    keys = data.columns.tolist()
    data["weight"] = origins.weight
    data["age65"] = origins.age65
    data["density"] = origins.weight * origins.cell_area / 10000
    data["short"] = origins.weight * (indicators["connector"] <= 100)
    full = data.groupby(keys, sort=True, as_index=False)[
        ["weight", "age65", "short", "density"]
    ].sum()
    return (
        full[keys + ["weight"]],
        full[["age65", "short", "density"]].rename_axis("row").reset_index(),
    )


def reconstruct(zones, bands, affine, streets, services, meals, radii=(540, 630, 720)):
    """Return grouped tables plus diagnostic distances for local comparison."""
    for item in [services, meals]:
        assert item.crs.to_epsg() == METRIC
    assert meals.geom_type.eq("Point").all()
    origins, missing = intersect(zones, bands, affine)
    homes = origins.geometry.array
    points = meals.geometry.array
    graph = Router(streets)
    base = graph.connect(homes)
    indicators = {"connector": base.connector}
    for name in ["care", "day", "park"]:
        choices = services.loc[services["type"] == name].geometry
        indicators[name] = graph.nearest(homes, base, choices, max(radii), parks=(name == "park"))
    links = graph.to_points(homes, base, points, max(radii))
    i, j = zones.sindex.query(points, predicate="dwithin", distance=max(radii) + 0.001)
    line = shapely.distance(points[i], zones.geometry.array[j])
    output = {}
    for radius in radii:
        z, weights = make_profiles(origins, indicators, links, radius)
        output["registry_" + str(radius)] = z
        take = line <= radius + 0.0001
        output["buffers_" + str(radius)] = pd.DataFrame(
            dict(circle=zones.circle.to_numpy(), candidates=strings(j[take], i[take], len(zones)))
        )
        if radius == 720:
            output["weights"] = weights
    origins = origins.assign(**indicators)
    return output, origins, links, missing


def demo():
    """Test directed same-link routing, endpoint movement and park access."""
    streets = gpd.GeoDataFrame(
        dict(
            u=[0, 1],
            v=[1, 2],
            length_m=[100.0, 100.0],
            direction=["yes", "no"],
            highway=["footway", "footway"],
        ),
        geometry=[
            shapely.LineString([(0.0, 0.0), (100.0, 0.0)]),
            shapely.LineString([(100.0, 0.0), (200.0, 0.0)]),
        ],
        crs=METRIC,
    )
    router = Router(streets)
    source = shapely.points([[20, 3], [160, 3]])
    access = router.connect(source)
    target = shapely.points([[65, 2], [125, 2]])
    links = router.to_points(source, access, target, 180)
    check = links.pivot(index="origin", columns="site", values="walk")
    np.testing.assert_allclose(check, [[50.0, 110.0], [np.inf, 40.0]])
    parks = [shapely.box(98, -3, 103, 3)]
    np.testing.assert_allclose(router.nearest(source, access, parks, 200, parks=True), [83.0, 63.0])
    tr = Transformer.from_crs(4326, 32649, always_xy=True)
    shape = shapely.box(*tr.transform(112.997, 27.996), *tr.transform(113.003, 28.004))
    zones = gpd.GeoDataFrame(dict(circle=["test"]), geometry=[shape], crs=METRIC)
    origins, missing = intersect(zones, np.ones((2, 2, 2)), (0.01, 0, 112.99, 0, -0.01, 28.01))
    assert len(origins) == 4 and 0 < origins.weight.sum() < 8 and missing == 0
    print("Synthetic tests passed for polygon intersections, directed walks and park access.")


if __name__ == "__main__":
    demo()
