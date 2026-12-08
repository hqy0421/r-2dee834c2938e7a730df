"""Enrollment-time detection of the same drawing re-submitted as a "转画".

A supplementary entry often repeats one physical leaf drawing after a rotation,
a uniform scale change, a translation, a different choice of the outline's first
point, or a few extra samples inserted on an existing edge.  The check here is
built to survive exactly those edits:

* every drawing is mapped into the base-to-tip canonical frame
  (:class:`leafprofile.morphology.geometry.Frame`), which removes translation,
  rotation and uniform scale exactly;
* the outline ring is split at the marked base/tip landmarks into two arcs and
  each arc is resampled by arc length, so a cyclic change of the array start
  and collinear densification do not change the comparison curve;
* lateral veins are matched as oriented polylines with a one-to-one assignment,
  because a similar outline alone must not collapse two specimens whose lateral
  veins are genuinely different.

A duplicate is reported only when the outline AND the vein strokes both match
within tight identity tolerances.  The judgment matcher
(:mod:`leafprofile.morphology.matcher`) is intentionally untouched: enrollment
guards the library, while every verdict still ranks the current reference set.
"""

from dataclasses import dataclass
from math import hypot
from statistics import mean

from .morphology.geometry import DrawingError, Frame, parse_sketch
from .matcher import Reference


ARC_SAMPLES = 96
VEIN_SAMPLES = 24
MIDRIB_SAMPLES = 24

# Canonical coordinates use the base-to-tip distance as one unit.  Exact
# similarity copies score ~0; the nearest genuinely distinct synthetic
# references (same recipe, different tooth phase / width perturbation) sit at
# outline means around 0.006 and vein costs around 0.002-0.005, while specimens
# with different lateral veins score at least ~0.06 on a matched branch or fail
# the branch-count gate outright.
OUTLINE_MEAN_LIMIT = 0.005
OUTLINE_MAX_LIMIT = 0.015
VEIN_MEAN_LIMIT = 0.012
VEIN_PAIR_LIMIT = 0.03
MIDRIB_MEAN_LIMIT = 0.02
MIDRIB_PAIR_LIMIT = 0.04

COUNT_MISMATCH_COST = 1.0


Point = tuple[float, float]


@dataclass(frozen=True)
class OutlineMetrics:
    mean_distance: float
    max_distance: float
    arc_means: tuple[float, ...]
    arc_maxes: tuple[float, ...]

    @property
    def matches(self) -> bool:
        return (self.mean_distance <= OUTLINE_MEAN_LIMIT
                and self.max_distance <= OUTLINE_MAX_LIMIT)

    def detail(self) -> dict:
        return {
            "mean": round(self.mean_distance, 6),
            "max": round(self.max_distance, 6),
            "arc_means": [round(value, 6) for value in self.arc_means],
            "arc_maxes": [round(value, 6) for value in self.arc_maxes],
        }


@dataclass(frozen=True)
class VeinMetrics:
    mean_cost: float
    max_cost: float
    branch_counts: tuple[int, int]
    midrib_counts: tuple[int, int]
    branch_pairs: tuple[tuple[int, int, float], ...]
    reason: str | None = None

    @property
    def matches(self) -> bool:
        if self.reason is not None:
            return False
        return (self.mean_cost <= VEIN_MEAN_LIMIT
                and self.max_cost <= VEIN_PAIR_LIMIT)

    def detail(self) -> dict:
        return {
            "mean_cost": round(self.mean_cost, 6),
            "max_cost": round(self.max_cost, 6),
            "branch_counts": list(self.branch_counts),
            "midrib_counts": list(self.midrib_counts),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DuplicateMatch:
    reference: Reference
    outline: OutlineMetrics
    veins: VeinMetrics

    @property
    def score(self) -> float:
        return self.outline.mean_distance + self.veins.mean_cost

    def detail(self) -> dict:
        return {
            "score": round(self.score, 6),
            "outline": self.outline.detail(),
            "veins": self.veins.detail(),
            "thresholds": {
                "outline_mean": OUTLINE_MEAN_LIMIT,
                "outline_max": OUTLINE_MAX_LIMIT,
                "vein_mean": VEIN_MEAN_LIMIT,
                "vein_pair": VEIN_PAIR_LIMIT,
            },
        }


def resample_chain(points, count):
    """Resample an ordered polyline to ``count`` points at equal arc length."""
    if count <= 1:
        return (points[0],) * count
    lengths = []
    total = 0.0
    for a, b in zip(points, points[1:]):
        length = hypot(b[0] - a[0], b[1] - a[1])
        lengths.append(length)
        total += length
    if total <= 1e-15:
        return (points[0],) * count
    result = []
    step = total / (count - 1)
    segment = 0
    consumed = 0.0
    for index in range(count):
        distance = index * step
        while segment < len(lengths) and consumed + lengths[segment] < distance - 1e-12:
            consumed += lengths[segment]
            segment += 1
        if segment >= len(lengths):
            result.append(points[-1])
            continue
        a = points[segment]
        b = points[segment + 1]
        length = lengths[segment]
        ratio = 0.0 if length == 0.0 else (distance - consumed) / length
        result.append((a[0] + (b[0] - a[0]) * ratio,
                       a[1] + (b[1] - a[1]) * ratio))
    return tuple(result)


def outline_arcs(edge, base, tip):
    """The two base→tip arcs of a closed ring, independent of array start."""
    n = len(edge)
    forward = []
    index = base
    while True:
        forward.append(edge[index])
        if index == tip:
            break
        index = (index + 1) % n
    backward = []
    index = base
    while True:
        backward.append(edge[index])
        if index == tip:
            break
        index = (index - 1) % n
    return forward, backward


def _pair_arc_distances(left_arcs, right_arcs, pairing):
    arc_means = []
    arc_maxes = []
    for left_index, right_index in pairing:
        sampled_left = resample_chain(left_arcs[left_index], ARC_SAMPLES)
        sampled_right = resample_chain(right_arcs[right_index], ARC_SAMPLES)
        distances = [hypot(p[0] - q[0], p[1] - q[1])
                     for p, q in zip(sampled_left, sampled_right)]
        arc_means.append(mean(distances))
        arc_maxes.append(max(distances))
    return tuple(arc_means), tuple(arc_maxes)


def outline_metrics(left, right):
    """Compare two canonicalized outlines as paired arc-length curves.

    The two base→tip arcs are paired as an unordered set so that reversing the
    ring's traversal direction (or any start-point convention) cannot change the
    verdict; cyclic start changes already disappear because arcs are split at
    the marked base/tip landmarks rather than at array index zero.
    """
    left_arcs = outline_arcs(left.edge, left.base, left.tip)
    right_arcs = outline_arcs(right.edge, right.base, right.tip)
    pairings = (((0, 0), (1, 1)), ((0, 1), (1, 0)))
    candidates = []
    for pairing in pairings:
        arc_means, arc_maxes = _pair_arc_distances(left_arcs, right_arcs, pairing)
        candidates.append((mean(arc_means), max(arc_maxes), arc_means, arc_maxes))
    mean_distance, max_distance, arc_means, arc_maxes = min(candidates, key=lambda item: item[0])
    return OutlineMetrics(mean_distance, max_distance, arc_means, arc_maxes)


def _branch_signature(points):
    """Orient a branch from its axis attachment toward its distal end."""
    if abs(points[0][1]) <= abs(points[-1][1]):
        chain = points
    else:
        chain = tuple(reversed(points))
    attachment = min(chain, key=lambda point: abs(point[1]))
    side = 1 if sum(point[1] for point in chain) >= 0 else -1
    return attachment[0], side, resample_chain(chain, VEIN_SAMPLES)


def _curve_distance(left, right):
    return mean(hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(left, right))


def _branch_cost(left, right):
    attach_left, side_left, curve_left = left
    attach_right, side_right, curve_right = right
    cost = _curve_distance(curve_left, curve_right)
    cost += 0.5 * abs(attach_left - attach_right)
    if side_left != side_right:
        cost += 0.25
    return cost


def hungarian(cost):
    """Minimum-weight perfect matching for a square cost matrix (e-maxx O(n^3))."""
    n = len(cost)
    if n == 0:
        return ()
    inf = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    assignment = [0] * (n + 1)
    way = [0] * (n + 1)
    for row in range(1, n + 1):
        assignment[0] = row
        column = 0
        minimum = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[column] = True
            current_row = assignment[column]
            delta = inf
            next_column = 0
            for candidate in range(1, n + 1):
                if used[candidate]:
                    continue
                reduced = cost[current_row - 1][candidate - 1] - u[current_row] - v[candidate]
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    way[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(n + 1):
                if used[candidate]:
                    u[assignment[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if assignment[column] == 0:
                break
        while True:
            previous = way[column]
            assignment[column] = assignment[previous]
            column = previous
            if column == 0:
                break
    pairs = []
    for column in range(1, n + 1):
        row = assignment[column]
        pairs.append((row - 1, column - 1, cost[row - 1][column - 1]))
    return tuple(pairs)


@dataclass(frozen=True)
class CanonicalSketch:
    base: int
    tip: int
    edge: tuple[Point, ...]
    midribs: tuple[tuple[Point, ...], ...]
    branches: tuple[tuple[float, int, tuple[Point, ...]], ...]


def canonicalize(raw_sketch) -> CanonicalSketch:
    sketch = parse_sketch(raw_sketch)
    frame = Frame.of(sketch)
    edge = tuple(frame.normalize(point) for point in sketch.edge)
    midribs = []
    branches = []
    for stroke in sketch.veins:
        points = tuple(frame.normalize(point) for point in stroke.points)
        if stroke.kind == "midrib":
            if len(points) >= 2 and points[0][0] > points[-1][0]:
                points = tuple(reversed(points))
            midribs.append(resample_chain(points, MIDRIB_SAMPLES))
        else:
            branches.append(_branch_signature(points))
    return CanonicalSketch(sketch.base, sketch.tip, edge, tuple(midribs), tuple(branches))


def vein_metrics(left: CanonicalSketch, right: CanonicalSketch) -> VeinMetrics:
    branch_counts = (len(left.branches), len(right.branches))
    midrib_counts = (len(left.midribs), len(right.midribs))
    if branch_counts[0] != branch_counts[1]:
        return VeinMetrics(COUNT_MISMATCH_COST, COUNT_MISMATCH_COST,
                           branch_counts, midrib_counts, (),
                           reason="侧脉数量不同")
    if midrib_counts[0] != midrib_counts[1]:
        return VeinMetrics(COUNT_MISMATCH_COST, COUNT_MISMATCH_COST,
                           branch_counts, midrib_counts, (),
                           reason="中脉数量不同")
    branch_pairs = ()
    branch_mean = 0.0
    branch_max = 0.0
    if left.branches:
        cost_matrix = [[_branch_cost(a, b) for b in right.branches]
                       for a in left.branches]
        branch_pairs = hungarian(cost_matrix)
        costs = [pair[2] for pair in branch_pairs]
        branch_mean = mean(costs)
        branch_max = max(costs)
    midrib_mean = 0.0
    midrib_max = 0.0
    if left.midribs:
        midrib_matrix = [[_curve_distance(a, b) for b in right.midribs]
                         for a in left.midribs]
        midrib_pairs = hungarian(midrib_matrix)
        midrib_costs = [pair[2] for pair in midrib_pairs]
        midrib_mean = mean(midrib_costs)
        midrib_max = max(midrib_costs)
    if midrib_mean > MIDRIB_MEAN_LIMIT or midrib_max > MIDRIB_PAIR_LIMIT:
        return VeinMetrics(midrib_mean, midrib_max, branch_counts, midrib_counts,
                           branch_pairs, reason="中脉形态不同")
    return VeinMetrics(branch_mean, branch_max, branch_counts, midrib_counts,
                       branch_pairs)


def compare_sketches(left_raw, right_raw) -> tuple[OutlineMetrics, VeinMetrics]:
    left = canonicalize(left_raw)
    right = canonicalize(right_raw)
    return outline_metrics(left, right), vein_metrics(left, right)


def find_duplicate(sketch: dict, references: list[Reference]) -> DuplicateMatch | None:
    """Return the existing reference that ``sketch`` is a 转画 of, if any.

    The best matching reference is returned only when both the outline and the
    vein gates pass.  ``None`` means the drawing may be enrolled as a new
    reference even if its edge resembles an existing one.
    """
    candidate = canonicalize(sketch)
    best: DuplicateMatch | None = None
    for ref in references:
        try:
            reference = canonicalize(ref.sketch)
            outline = outline_metrics(candidate, reference)
            veins = vein_metrics(candidate, reference)
        except DrawingError:
            # A stored reference must always parse; skip anything unreadable
            # rather than blocking the enrollment of a valid new specimen.
            continue
        if not outline.matches or not veins.matches:
            continue
        match = DuplicateMatch(ref, outline, veins)
        if best is None or match.score < best.score:
            best = match
    return best
