from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from pymatgen.core import Composition

from mofmotion.graph import _symbols
from mofmotion.units import _components

PROBE = 1.65
SPACING = 0.2
_MIN_VOXELS = 8


@dataclass
class Channel:
    label: int
    dimension: int
    fraction: float
    lcd: float


@dataclass
class Pores:
    structure: object = field(repr=False)
    probe: float
    shape: tuple[int, int, int]
    distance: np.ndarray = field(repr=False)
    nearest: np.ndarray = field(repr=False)
    labels: np.ndarray = field(repr=False)
    channels: list[Channel]
    lcd: float
    pld: float
    dimension: int
    bottleneck: np.ndarray
    window: np.ndarray
    void: float
    accessible: float
    volume: float
    lining: np.ndarray
    removed: str

    def exposure(self) -> dict[str, float]:
        counts = Counter()
        for symbol, n in zip(_symbols(self.structure), self.lining, strict=True):
            counts[symbol] += int(n)
        total = sum(counts.values()) or 1
        return {s: n / total for s, n in sorted(counts.items(), key=lambda x: -x[1]) if n}

    def summary(self) -> str:
        labels = [site.label for site in self.structure]
        channels = Counter(c.dimension for c in self.channels)
        kinds = "，".join(
            f"{d} 维孔道 ×{n}" if d else f"封闭孔穴 ×{n}" for d, n in sorted(channels.items())
        )
        lines = [
            f"LCD {self.lcd:.2f} Å  PLD {self.pld:.2f} Å  探针 {self.probe:.2f} Å"
            f"（{'可通过，' + str(self.dimension) + ' 维' if self.dimension else '不可通过'}）",
            f"  孔隙率 {self.void:.3f}  可及 {self.accessible:.3f}（{self.volume:.3f} cm³/g）"
            + (f"  {kinds}" if kinds else ""),
            "  瓶颈窗口：" + (" ".join(labels[k] for k in self.window) or "—"),
        ]
        if self.removed:
            lines.insert(1, f"  已去除客体 {self.removed} 后计算")
        exposure = self.exposure()
        if exposure:
            lines.append(
                "  孔壁暴露：" + " ".join(f"{s} {f:.0%}" for s, f in list(exposure.items())[:6])
            )
        return "\n".join(lines)


def _radii(symbols: list[str]) -> np.ndarray:
    from pymatgen.core import Element

    out = []
    for s in symbols:
        r = Element(s).van_der_waals_radius
        out.append(float(r) if r else 2.0)
    return np.array(out)


def _images(lattice: np.ndarray, reach: float) -> np.ndarray:
    volume = abs(np.linalg.det(lattice))
    heights = [volume / np.linalg.norm(np.cross(lattice[i - 2], lattice[i - 1])) for i in range(3)]
    n = [int(np.ceil(reach / h)) + 1 for h in heights]
    shape = tuple(2 * k + 1 for k in n)
    return np.indices(shape).reshape(3, -1).T - n


def _field(frac, lattice, radii, shape):
    from scipy.spatial import cKDTree

    points = (np.indices(shape).reshape(3, -1).T / shape) @ lattice
    reach = 0.5 * np.linalg.norm(lattice, axis=1).sum() + radii.max()
    images = _images(lattice, reach)
    d = np.full(len(points), np.inf)
    nearest = np.zeros(len(points), dtype=int)
    for r in np.unique(radii):
        members = np.flatnonzero(radii == r)
        tiled = ((frac[members] % 1)[None] + images[:, None]).reshape(-1, 3) @ lattice
        dist, k = cKDTree(tiled).query(points, workers=1 if len(points) < 4096 else -1)
        dist -= r
        better = dist < d
        d[better] = dist[better]
        nearest[better] = members[k[better] % len(members)]
    return d.reshape(shape), nearest.reshape(shape)


def _label(mask: np.ndarray, *, dimensions_only=False):
    from scipy import ndimage

    labels, n = ndimage.label(mask)
    if not n:
        return (None if dimensions_only else np.full(mask.shape, -1)), []
    planes = (labels.swapaxes(0, axis) for axis in range(3))
    if n == 1:
        # Each joined pair of faces adds one independent period.
        dimension = sum(int((p[-1] & p[0]).any()) for p in planes)
        return (None if dimensions_only else np.subtract(labels, 1, dtype=int)), [dimension]
    edges = []
    for plane, image in zip(planes, np.eye(3, dtype=int), strict=True):
        hi, lo = plane[-1], plane[0]
        both = (hi > 0) & (lo > 0)
        if not both.any():
            continue
        # Lexicographic seam order with a scalar key for each pair of labels.
        for key in np.unique(hi[both].astype(np.int64) * (n + 1) + lo[both]):
            p, q = divmod(int(key), n + 1)
            edges.append((p - 1, q - 1, image))
    component, _, dims = _components(n, edges)
    return (None if dimensions_only else np.concatenate(([-1], component))[labels]), dims


def _percolates(d: np.ndarray, t: float) -> bool:
    _, dims = _label(d >= t, dimensions_only=True)
    return any(dims)


def _occupiable(d, centers, lattice, probe):
    from scipy.spatial import cKDTree

    shape = d.shape
    occupied = centers.copy()
    candidate = (d > 0) & ~centers
    if not centers.any() or not candidate.any():
        return occupied
    source = np.argwhere(centers) / shape
    volume = abs(np.linalg.det(lattice))
    margin = np.array(
        [
            probe * np.linalg.norm(np.cross(lattice[i - 2], lattice[i - 1])) / volume
            for i in range(3)
        ]
    )
    # Each face test depends only on the corresponding coordinate and image shift.
    faces = [
        [((x + k) > -width) & ((x + k) < 1 + width) for k in (-1, 0, 1)]
        for x, width in zip(source.T, margin, strict=True)
    ]
    tiled = [
        source[x & y & z] + shift
        for shift, (x, y, z) in zip(product((-1, 0, 1), repeat=3), product(*faces), strict=True)
    ]
    tree = cKDTree(np.concatenate(tiled) @ lattice)
    points = (np.argwhere(candidate) / shape) @ lattice
    dist, _ = tree.query(
        points, distance_upper_bound=probe, workers=1 if len(points) < 4096 else -1
    )
    occupied[candidate] = np.isfinite(dist)
    return occupied


def pores(
    structure,
    *,
    probe: float = PROBE,
    spacing: float = SPACING,
    keep: np.ndarray | None = None,
    shape: tuple[int, int, int] | None = None,
) -> Pores:
    if keep is None:
        from mofmotion.graph import bond_graph
        from mofmotion.units import structural_units

        keep = structural_units(bond_graph(structure)).framework
    keep = np.asarray(keep, bool)
    sites = np.flatnonzero(keep)
    lattice = structure.lattice.matrix
    if shape is None:
        shape = tuple(max(int(np.ceil(x / spacing)), 4) for x in structure.lattice.abc)
    radii = _radii([s for s, k in zip(_symbols(structure), keep, strict=True) if k])
    d, nearest = _field(structure.frac_coords[sites], lattice, radii, shape)
    nearest = sites[nearest]

    values = np.unique(d[d > 0])
    pld, bottleneck, window = 0.0, np.full(3, np.nan), np.zeros(0, int)
    if len(values) and _percolates(d, values[0]):
        lo, hi = 0, len(values) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if _percolates(d, values[mid]) else (lo, mid - 1)
        critical = values[lo]
        pld = 2 * float(critical)
        labels, dims = _label(d >= critical)
        through = np.array([*dims, 0], bool)[labels] & (d == critical)
        bottleneck = np.asarray(np.unravel_index(through.argmax(), shape)) / shape
        window = _window(structure, sites, radii, bottleneck, critical + spacing)

    labels, dims = _label(d >= probe)
    # Label -1 indexes the extra background bin.
    sizes = np.bincount(labels.ravel() + 1, minlength=len(dims) + 1)[1:]
    peaks = np.full(len(dims) + 1, -np.inf)
    np.maximum.at(peaks, labels, d)
    channels = [
        Channel(c, dim, int(sizes[c]) / labels.size, 2 * float(peaks[c]))
        for c, dim in enumerate(dims)
        if sizes[c] >= _MIN_VOXELS or dim
    ]
    channels.sort(key=lambda ch: (-ch.dimension, -ch.fraction))
    through = np.array([*dims, 0], bool)[labels]
    dimension = max(dims, default=0)
    occupied = _occupiable(d, through, lattice, probe)

    lining = np.bincount(nearest[(labels >= 0) & (d < probe + spacing)], minlength=len(structure))
    mass = sum(structure[k].species.weight for k in sites)
    accessible = float(occupied.mean())
    volume = accessible * structure.volume * 0.602214076 / mass if mass else 0.0
    guests = sum((structure[k].species for k in np.flatnonzero(~keep)), Composition())
    return Pores(
        structure,
        probe,
        tuple(shape),
        d,
        nearest,
        labels,
        channels,
        2 * float(d.max()),
        pld,
        dimension,
        bottleneck,
        window,
        float((d > 0).mean()),
        accessible,
        float(volume),
        lining,
        guests.hill_formula.replace(" ", "") if guests else "",
    )


def _window(structure, sites, radii, point, limit) -> np.ndarray:
    lattice = structure.lattice.matrix
    delta = structure.frac_coords[sites] - point
    delta -= np.rint(delta)
    shifts = np.array(list(product((-1, 0, 1), repeat=3)))
    dist = np.linalg.norm((delta[:, None] + shifts[None]) @ lattice, axis=2).min(axis=1) - radii
    close = np.flatnonzero(dist <= limit)
    return sites[close[np.argsort(dist[close])]]


@dataclass
class PoreEvent:
    kind: str
    a: list[int]
    b: list[int]
    dimension_a: list[int]
    dimension_b: list[int]
    fraction_a: float
    fraction_b: float


def pore_events(pa: Pores, pb: Pores, overlap: float = 0.05) -> list[PoreEvent]:
    if pa.shape != pb.shape:
        raise ValueError("两态孔道网格形状不同，无法逐点对应")
    ca = {c.label: c for c in pa.channels}
    cb = {c.label: c for c in pb.channels}
    la, lb = pa.labels.ravel(), pb.labels.ravel()
    both = np.isin(la, list(ca)) & np.isin(lb, list(cb))
    edges = []
    if both.any():
        stride = int(lb[both].max()) + 1
        keys, counts = np.unique(la[both].astype(np.int64) * stride + lb[both], return_counts=True)
        size_a, size_b = np.bincount(la[la >= 0]), np.bincount(lb[lb >= 0])
        for key, n in zip(keys, counts, strict=True):
            p, q = divmod(int(key), stride)
            if n >= max(_MIN_VOXELS, overlap * min(size_a[p], size_b[q])):
                edges.append((p, q))

    ia = {k: i for i, k in enumerate(ca)}
    ib = {k: i for i, k in enumerate(cb, len(ca))}
    zero = np.zeros(3, int)
    component, _, _ = _components(len(ia) + len(ib), [(ia[p], ib[q], zero) for p, q in edges])
    groups = defaultdict(lambda: ([], []))
    for side, index in enumerate((ia, ib)):
        for label, i in index.items():
            groups[component[i]][side].append(label)
    events = []
    for a, b in groups.values():
        a.sort()
        b.sort()
        if not a or not b:
            kind = "opened" if b else "closed"
        elif len(a) == 1:
            kind = "kept" if len(b) == 1 else "split"
        else:
            kind = "merged" if len(b) == 1 else "rearranged"
        events.append(
            PoreEvent(
                kind,
                a,
                b,
                [ca[k].dimension for k in a],
                [cb[k].dimension for k in b],
                sum(ca[k].fraction for k in a),
                sum(cb[k].fraction for k in b),
            )
        )
    events.sort(key=lambda e: -(e.fraction_a + e.fraction_b))
    return events
