"""Recreate Fig. 2 with the study-area geometries.
Requires cleaned source layers in addition to the grouped publication data.
See SPATIAL_METHODS.md. Street linework © OpenStreetMap contributors.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt, patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

BASE = Path(__file__).resolve().parent.parent / "cities_r22"
ink = "#132c3c"
teal = "#026b6a"
rust = "#ba431c"
gray = "#567080"
pale = "#c0d1d8"
light = "#dfe8eb"
mint = "#63b8aa"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#9badb5",
        "pdf.fonttype": 42,
        "pdf.compression": 8,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
    }
)


def finish(f, n, out):
    for a in f.axes:
        if not a.axison:
            a.set_xlabel("")
            a.set_ylabel("")
    f.canvas.draw()
    for t in f.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        assert not any(0x4E00 <= ord(c) <= 0x9FFF for c in t.get_text())
        b = t.get_window_extent(f.canvas.get_renderer())
        if b.x0 < -1 or b.x1 > f.bbox.width + 1 or b.y0 < -1 or b.y1 > f.bbox.height + 1:
            print("Check", n, t.get_text())
    f.savefig(
        DEST / f"Fig_{n}.pdf",
        metadata={"CreationDate": None, "ModDate": None, "Author": "", "Creator": "Matplotlib"},
    )
    f.savefig(out / f"Fig_{n}.png", dpi=350)
    plt.close(f)


def label(f, x, y, l, text):
    f.text(x, y, l, weight="bold", fontsize=12, va="center", color=rust)
    f.text(x + 0.027, y, text, weight="bold", fontsize=11.2, va="center")


def scale(a, x, y, d, title):
    k = d * 0.06
    a.plot([x, x + d], [y, y], lw=1.4, color=ink, zorder=5)
    for xx in [x, x + d]:
        a.plot([xx, xx], [y - k * 0.4, y + k * 0.4], lw=1, color=ink, zorder=5)
    a.text(
        x + 0.5 * d,
        y + k * 0.72,
        title,
        ha="center",
        va="bottom",
        fontsize=8.6,
        zorder=6,
        path_effects=[pe.withStroke(linewidth=2.3, foreground="white")],
    )


def north(a, x, y, h):
    a.annotate(
        "N",
        xy=(x, y),
        xytext=(x, y - h),
        ha="center",
        va="center",
        fontsize=9,
        weight="bold",
        arrowprops=dict(arrowstyle="-|>", lw=1.1, color=ink),
        zorder=7,
    )


def dot(c, l):
    return Line2D([], [], marker="o", color=c, linestyle="none", label=l, ms=6)


def render_location(zones, origins, links, streets, destination=None):
    """Use the four in-memory tables specified by the reconstruction note."""
    out = Path(destination) if destination is not None else ROOT / "artwork"
    out.mkdir(parents=True, exist_ok=True)
    assert all(frame.crs.to_epsg() == 32649 for frame in [zones, origins, streets])
    g = zones[["circle", "geometry"]].set_index("circle").copy()
    assert len(g) == 400 and g.index.is_unique
    u = pd.read_csv(BASE / "results/inventory.csv").set_index("circle").loc[g.index]
    g["district"] = u.district
    names = pd.read_csv(BASE / "evidence/names.csv").set_index("name").circle
    names = names.rename(index={names[names == "C221"].index.item(): "Dongjing (Changsha)"})
    d = origins.copy()
    d["count"] = d[["care", "meal", "day", "park"]].le(720).sum(axis=1)
    pop = d.groupby("circle").weight.sum().reindex(g.index, fill_value=0)
    zero = d.loc[d["count"] == 0].groupby("circle").weight.sum().reindex(g.index, fill_value=0)
    np.testing.assert_allclose(pop, u.population, atol=2.0e-5, rtol=0)
    np.testing.assert_allclose(zero, u.priority, atol=2.0e-5, rtol=0)
    passing = u[["care", "day", "park", "meal"]].min(axis=1) > 0
    assert u[passing].nlargest(2, "priority").index.tolist() == [
        names["Dongjing (Changsha)"],
        names["Chilinglu"],
    ]
    f = plt.figure(figsize=(9.5, 6.72))
    label(f, 0.014, 0.956, "A", "Changsha’s 400 living circles")
    label(f, 0.534, 0.956, "B", "Dongjing (Changsha)")
    label(f, 0.548, 0.506, "C", "Chilinglu")
    a = f.add_axes([0.01, 0.17, 0.525, 0.735])
    a.set_axis_off()
    c = ["#e7ecee", "#ffdb9d", "#f09358", "#d4562d", "#8c2916"]
    ix = np.where(
        u[["care", "day", "park", "meal"]].min(axis=1) == 0,
        0,
        np.searchsorted([250, 750, 1500], u.priority, side="right") + 1,
    )
    g.plot(ax=a, color=np.take(c, ix), edgecolor="white", lw=0.29)
    g.dissolve("district").boundary.plot(ax=a, color="#728999", lw=0.58)
    for name, x, y in [
        ("Wangcheng", 676.8, 3140),
        ("Kaifu", 699.8, 3132),
        ("Yuelu", 678.4, 3113.5),
        ("Tianxin", 692, 3101.8),
        ("Yuhua", 708, 3106),
        ("Changsha\nCounty", 710, 3124.9),
        ("Furong", 703.7, 3119.6),
    ]:
        a.text(
            x * 1000,
            y * 1000,
            name,
            ha="center",
            fontsize=9,
            weight="bold",
            va="center",
            path_effects=[pe.withStroke(linewidth=2.4, foreground="white")],
        )
    a.set_xlim(661000, 720000)
    a.set_ylim(3088300, 3151000)
    north(a, 716000, 3149200, 5000)
    scale(a, 665000, 3093300, 10000, "10 km")
    f.text(
        0.017,
        0.142,
        "Priority residents in circles with all four types",
        fontsize=9.4,
        weight="bold",
    )
    handles = [
        Patch(facecolor=v, label=l)
        for v, l in zip(c, ["Type missing", "0–249", "250–749", "750–1,499", "1,500+"])
    ]
    f.legend(
        handles=handles,
        ncol=3,
        loc="center left",
        bbox_to_anchor=(0.006, 0.075),
        columnspacing=1.1,
        handlelength=1.45,
        handletextpad=0.55,
        labelspacing=0.78,
        fontsize=9.1,
    )
    for k, (code, text) in enumerate([(names["Dongjing (Changsha)"], "B"), (names["Chilinglu"], "C")]):
        v = d[d.circle == code]
        poly = g.loc[[code]]
        x, y = poly.geometry.centroid.iloc[0].coords[0]
        a.annotate(
            text,
            xy=(x, y),
            xytext=(x + (8600 if k == 0 else -8100), y + (-2900 if k == 0 else 1300)),
            ha="center",
            va="center",
            color="white",
            weight="bold",
            bbox=dict(boxstyle="circle,pad=.20", fc=ink, ec="white", lw=0.8),
            arrowprops=dict(arrowstyle="-", color=ink, lw=1.05, shrinkA=0, shrinkB=0),
            zorder=9,
        )
        ax = f.add_axes([0.544, 0.59 - k * 0.45, 0.445, 0.321])
        ax.set_axis_off()
        xmin, ymin, xmax, ymax = poly.total_bounds
        xm, ym = (xmin + xmax) / 2, (ymin + ymax) / 2
        bh = max((ymax - ymin) * 0.538, (xmax - xmin) * 0.30)
        bw = bh * 1.92
        box = (xm - bw, ym - bh, xm + bw, ym + bh)
        e = streets.cx[box[0] : box[2], box[1] : box[3]]
        e.plot(ax=ax, color="#d1dde0", lw=0.44)
        poly.boundary.plot(ax=ax, color=ink, lw=1)
        z = v["count"]
        cl = np.select([z == 0, z == 4], [rust, teal], default="#9db1bd")
        ax.scatter(
            v.geometry.x,
            v.geometry.y,
            s=0.64 * v.weight,
            c=cl,
            lw=0.13,
            edgecolors="white",
            zorder=3,
        )
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        scale(ax, box[0] + bw * 0.04, box[1] + bh * 0.09, 500, "500 m")
        north(ax, box[2] - bw * 0.09, box[3] - bh * 0.1, bh * 0.36)
        f.text(
            0.979,
            0.956 - 0.45 * k,
            f"{u.loc[code,'priority']/u.loc[code,'population']:.1%} reach none",
            ha="right",
            va="center",
            fontsize=9.8,
        )
    f.legend(
        handles=[dot(rust, "None"), dot("#9db1bd", "One to three"), dot(teal, "All four")],
        ncol=3,
        bbox_to_anchor=(0.68, 0.09),
        loc="center",
        columnspacing=1,
        handlelength=1.0,
        handletextpad=0.35,
    )
    f.text(0.68, 0.04, "Types within 720 m on foot", ha="center", fontsize=9)
    f.text(0.923, 0.04, "Older residents", ha="center", fontsize=9)
    for x, wt in [(0.883, 25), (0.94, 200)]:
        marker = Line2D(
            [x],
            [0.09],
            marker="o",
            color=gray,
            ls="none",
            markersize=np.sqrt(0.64 * wt),
            transform=f.transFigure,
        )
        f.add_artist(marker)
        f.text(x + 0.015, 0.09, str(wt), fontsize=9.0, va="center")
    finish(f, 2, out)
ROOT=Path(__file__).resolve().parent
DEST=ROOT.parents[1]/'outputs/Cities_R24_招募与空间公平_2026-12-22/Figures'
if __name__=='__main__':
    import geopandas as gp
    z=gp.read_file(ROOT.parent/'round4/spatial/exclusive_circle_zones.gpkg').sort_values('circle_id')
    z['circle']=[f'C{i+1:03d}' for i in range(len(z))]
    a=pd.read_csv(ROOT.parents[1]/'outputs/长沙养老研究_第二十轮/derived/frame.csv.gz',usecols=['case_id','x','y','circle_population','base_H','base_M','base_S','base_G'])
    a=a.rename(columns=dict(base_H='care',base_M='meal',base_S='day',base_G='park',circle_population='weight'))
    a['circle']=a.case_id.map(dict(zip(z.circle_id,z.circle)))
    o=gp.GeoDataFrame(a,geometry=gp.points_from_xy(a.x,a.y),crs=z.crs)
    box=z.loc[z.circle.isin(['C221','C103'])].total_bounds+np.array([-4500,-4000,4500,4000])
    streets=gp.read_file(ROOT.parent/'round4/analysis/macro_network.gpkg',layer='walking_segments',bbox=tuple(box))
    render_location(z,o,None,streets)
