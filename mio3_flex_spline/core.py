"""Mio3 Flex Curve Mesh Lab.

A mesh-first controller experiment for Mio3 Flex Path Deform.

Each path emitted by Mio3 Flex stays an independent controller chain.  The
controller Curve datablock contains one isolated Bezier point per control
anchor, so it has no visible connecting segments.  The evaluated Mio3 Flex
paths are drawn by the GPU overlay instead.

When (and only when) exactly two complete controller chains are selected,
their points are interpreted as a temporary shared master path plus stable
per-chain offsets.  This relationship is derived from selection and is never
stored as a permanent link.
"""

from __future__ import annotations

import json
import math
import sys
import traceback

import bpy
import bmesh
import gpu
from bpy.types import Operator
from bpy.props import BoolProperty
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, Quaternion, Matrix


PATH_LAYER = "mio3_flex_lab_path_id"
FACTOR_LAYER = "mio3_flex_lab_path_factor"
CONTROLLER_TAG = "mio3_flex_lab_controller"
CONTROLLER_PATHS = "mio3_flex_lab_paths"
CONTROLLER_SEGMENTS = "mio3_flex_lab_segments"
CONTROLLER_SIGNATURE = "mio3_flex_lab_signature"
CONTROLLER_MODE_SIGNATURE = "mio3_flex_lab_mode_signature"
CONTROLLER_SELECTED_PATHS = "mio3_flex_lab_selected_paths"
CONTROLLER_SHARED_STATE = "mio3_flex_lab_shared_state"
CONTROLLER_TOPOLOGY_SIGNATURE = "mio3_flex_lab_topology_signature"
CONTROLLER_ROUNDNESS_SIGNATURE = "mio3_flex_lab_roundness_signature"
CONTROLLER_PATH_COUNTER = "mio3_flex_lab_next_path_id"

_ADDON_ENABLED = False
_PATCHED_CLASSES = []
_TIMER_REGISTERED = False
_SYNC_LOCK = False
_PATH_DRAW_HANDLER = None
_PATH_DRAW_CACHE = {}
_GPU_BATCH_CACHE = {}
_PATH_DRAW_SHADER = None
_POINT_DRAW_SHADER = None
_KEYMAP_ITEMS = []
_LAST_PICKED_ANCHOR = {}
_DIAGNOSTIC_ONCE = set()


def _diag(message):
    print(f"[Mio3 Flex Curve Mesh Lab] {message}")


def _diag_once(key, message):
    if key not in _DIAGNOSTIC_ONCE:
        _DIAGNOSTIC_ONCE.add(key)
        _diag(message)


def _get_flex_class():
    """Return the loaded Mio3 Flex Path Deform operator class."""
    for module in tuple(sys.modules.values()):
        if module is None:
            continue
        module_name = getattr(module, "__name__", "")
        if not (module_name.endswith(".modules.curve_edges") or module_name.endswith(".curve_edges")):
            continue
        cls = getattr(module, "MESH_OT_mio3_curve_edges", None)
        if isinstance(cls, type) and callable(getattr(cls, "finish_deform", None)):
            return module, cls
    for module in tuple(sys.modules.values()):
        if module is None:
            continue
        cls = getattr(module, "MESH_OT_mio3_curve_edges_base", None)
        if isinstance(cls, type) and callable(getattr(cls, "finish_deform", None)):
            return module, cls
    return None, None


def _path_frames(path):
    """Stable parallel-transport frames along a polyline."""
    points = [Vector(point) for point in path]
    if not points:
        return []
    if len(points) == 1:
        return [(points[0], Vector((0, 0, 1)), Vector((1, 0, 0)), Vector((0, 1, 0)))]

    tangents = []
    for index in range(len(points)):
        if index == 0:
            tangent = points[1] - points[0]
        elif index == len(points) - 1:
            tangent = points[-1] - points[-2]
        else:
            tangent = points[index + 1] - points[index - 1]
        if tangent.length < 1e-10:
            tangent = tangents[-1].copy() if tangents else Vector((0, 0, 1))
        tangents.append(tangent.normalized())

    axes = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
    tangent = tangents[0]
    reference = min(axes, key=lambda axis: abs(axis.dot(tangent)))
    normal = reference - tangent * reference.dot(tangent)
    if normal.length < 1e-10:
        normal = Vector((1, 0, 0))
    normal.normalize()
    binormal = tangent.cross(normal).normalized()
    frames = [(points[0], tangent.copy(), normal.copy(), binormal.copy())]

    previous_tangent = tangent
    for index in range(1, len(points)):
        tangent = tangents[index]
        cross = previous_tangent.cross(tangent)
        dot = max(-1.0, min(1.0, previous_tangent.dot(tangent)))
        if cross.length > 1e-9:
            normal = Quaternion(cross.normalized(), math.atan2(cross.length, dot)) @ normal
        normal -= tangent * normal.dot(tangent)
        if normal.length < 1e-9:
            reference = min(axes, key=lambda axis: abs(axis.dot(tangent)))
            normal = reference - tangent * reference.dot(tangent)
        normal.normalize()
        binormal = tangent.cross(normal).normalized()
        frames.append((points[index], tangent.copy(), normal.copy(), binormal.copy()))
        previous_tangent = tangent
    return frames


def _calc_mio3_spline(points, segments, roundness, closed=False):
    """Mio3 Flex Hermite spline with per-anchor roundness (0 sharp .. 1 smooth)."""
    points = [Vector(point) for point in points]
    if len(points) < 2:
        return [tuple(point) for point in points]

    count = len(points)
    values = list(roundness or [])
    if len(values) != count:
        if not values:
            values = [0.5] * count
        elif len(values) == 1:
            values *= count
        else:
            fixed = []
            for i in range(count):
                pos = i * (len(values) - 1) / max(1, count - 1)
                left = int(pos)
                right = min(len(values) - 1, left + 1)
                t = pos - left
                fixed.append(values[left] * (1.0 - t) + values[right] * t)
            values = fixed
    clamps = [2.0 * max(0.0, min(1.0, float(value))) for value in values]

    if closed:
        padded = [points[-1]] + points + [points[0], points[1]]
    else:
        padded = [points[0]] + points + [points[-1], points[-1]]

    result = []
    steps = max(1, int(segments))
    for index in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[index - 1:index + 3]
        m1 = p2 - p0
        m2 = p3 - p1
        d1 = (p2 - p1).length
        d0 = (p1 - p0).length
        limit1 = clamps[(index - 1) % count] * min(d0, d1)
        if m1.length > limit1 and m1.length > 0.0:
            m1 *= limit1 / m1.length
        d2 = (p3 - p2).length
        limit2 = clamps[index % count] * min(d1, d2)
        if m2.length > limit2 and m2.length > 0.0:
            m2 *= limit2 / m2.length

        for step in range(steps):
            t = step / steps
            t2 = t * t
            t3 = t2 * t
            h00 = 2.0 * t3 - 3.0 * t2 + 1.0
            h10 = t3 - 2.0 * t2 + t
            h01 = -2.0 * t3 + 3.0 * t2
            h11 = t3 - t2
            p = h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2
            result.append(tuple(p))
    result.append(tuple(padded[-2]))
    if closed:
        result.append(result[0])
    return result


def _path_signature(paths):
    return [
        [
            [round(float(c), 6) for c in point]
            for point in path["points"]
        ] + [[round(float(v), 6) for v in path["roundness"]]]
        for path in paths
    ]


def _topology_signature(mesh):
    return (len(mesh.vertices), len(mesh.edges), len(mesh.polygons))


def _controller_paths(controller):
    try:
        paths = json.loads(controller.get(CONTROLLER_PATHS, "[]"))
        return [item for item in paths if isinstance(item, dict) and isinstance(item.get("splines"), list)]
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def _read_path_data(controller):
    """Read isolated Bezier-point splines as independent paths."""
    if controller is None or controller.type != 'CURVE' or not controller.data.splines:
        return []
    target = getattr(controller, "mio3s_target", None)
    if target is None:
        return []
    controller_to_target = target.matrix_world.inverted_safe() @ controller.matrix_world
    result = []
    for info in _controller_paths(controller):
        points = []
        roundness = []
        valid = True
        for spline_index in info["splines"]:
            try:
                spline = controller.data.splines[int(spline_index)]
                if spline.type != 'BEZIER' or len(spline.bezier_points) != 1:
                    valid = False
                    break
                point = spline.bezier_points[0]
                points.append(controller_to_target @ Vector(point.co))
                roundness.append(max(0.0, min(1.0, float(point.radius) - 1.0)))
            except (IndexError, TypeError, ReferenceError):
                valid = False
                break
        if valid and len(points) >= 2:
            result.append({
                "id": int(info["id"]),
                "splines": [int(index) for index in info["splines"]],
                "points": points,
                "roundness": roundness,
            })
    return result


def _point_is_selected(point):
    return bool(
        point.select_control_point
        or point.select_left_handle
        or point.select_right_handle
    )


def _shared_state(controller):
    try:
        raw = controller.get(CONTROLLER_SHARED_STATE, "")
        state = json.loads(raw) if raw else None
        return state if isinstance(state, dict) and len(state.get("ids", [])) == 2 else None
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _read_shared_master(controller):
    state = _shared_state(controller)
    target = getattr(controller, "mio3s_target", None)
    if not state or target is None:
        return None
    to_target = target.matrix_world.inverted_safe() @ controller.matrix_world
    points = []
    roundness = []
    for spline_index in state.get("master_splines", []):
        try:
            spline = controller.data.splines[int(spline_index)]
            if spline.type != 'BEZIER' or len(spline.bezier_points) != 1:
                return None
            point = spline.bezier_points[0]
            points.append(to_target @ Vector(point.co))
            roundness.append(max(0.0, min(1.0, float(point.radius) - 1.0)))
        except (IndexError, TypeError, ReferenceError):
            return None
    if len(points) < 2:
        return None
    return points, roundness


def _visible_selection_paths(controller):
    state = _shared_state(controller)
    if state:
        return [{"id": -1, "splines": [int(i) for i in state.get("master_splines", [])]}]
    return _controller_paths(controller)


def _selected_controller_paths(controller, paths):
    """Controller-level selection state set by L/Shift+L, independent of anchor sub-selection."""
    state = _shared_state(controller)
    if state:
        return [int(value) for value in state["ids"]]
    if controller.mode != 'EDIT':
        return []
    try:
        wanted = [int(value) for value in json.loads(controller.get(CONTROLLER_SELECTED_PATHS, "[]"))]
    except (TypeError, ValueError, json.JSONDecodeError):
        wanted = []
    available = {path["id"] for path in paths}
    active = [path_id for path_id in wanted if path_id in available]
    if active != wanted:
        controller[CONTROLLER_SELECTED_PATHS] = json.dumps(active, separators=(",", ":"))
    return active


def _activate_shared_mode(controller, path_ids):
    """Create a temporary editable master path and hide the two source chains."""
    if _shared_state(controller):
        return True
    if len(path_ids) != 2:
        return False
    target = controller.mio3s_target
    if target is None:
        return False
    path_data = _read_path_data(controller)
    by_id = {path["id"]: path for path in path_data}
    if any(int(path_id) not in by_id for path_id in path_ids):
        return False
    shared = _make_shared_pair(by_id[int(path_ids[0])], by_id[int(path_ids[1])])
    if shared is None:
        _diag("Общий контроллер не создан: не удалось сопоставить две цепочки.")
        return False

    was_edit = controller.mode == 'EDIT'
    context = bpy.context
    if was_edit:
        context.view_layer.objects.active = controller
        bpy.ops.object.mode_set(mode='OBJECT')

    curve_data = controller.data
    for path_id in shared["ids"]:
        for spline_index in by_id[path_id]["splines"]:
            curve_data.splines[spline_index].hide = True

    target_to_controller = controller.matrix_world.inverted_safe() @ target.matrix_world
    first_master_index = len(curve_data.splines)
    for point, value in zip(shared["master"], shared["roundness"]):
        spline = curve_data.splines.new('BEZIER')
        bp = spline.bezier_points[0]
        bp.co = target_to_controller @ point
        bp.handle_left_type = 'VECTOR'
        bp.handle_right_type = 'VECTOR'
        bp.radius = 1.0 + max(0.0, min(1.0, float(value)))
        bp.select_control_point = True
        bp.select_left_handle = False
        bp.select_right_handle = False

    master_indices = list(range(first_master_index, first_master_index + len(shared["master"])))
    state = {
        "ids": [int(value) for value in shared["ids"]],
        "master_splines": master_indices,
        "offsets": {
            str(path_id): [[float(v.x), float(v.y), float(v.z)] for v in offsets]
            for path_id, offsets in shared["offsets"].items()
        },
        "reversed": {str(path_id): bool(value) for path_id, value in shared["reversed"].items()},
        "source_factors": {
            str(path_id): [float(value) for value in factors]
            for path_id, factors in shared["source_factors"].items()
        },
    }
    controller[CONTROLLER_SHARED_STATE] = json.dumps(state, separators=(",", ":"))
    controller[CONTROLLER_SELECTED_PATHS] = json.dumps([int(value) for value in shared["ids"]], separators=(",", ":"))
    curve_data.update_tag()
    controller.update_tag(refresh={'DATA'})

    if was_edit:
        context.view_layer.objects.active = controller
        bpy.ops.object.mode_set(mode='EDIT')
        for index in master_indices:
            point = controller.data.splines[index].bezier_points[0]
            point.select_control_point = True
    _diag("Активирован временный общий master: исходные цепочки скрыты, редактируются точки общей кривой.")
    _sync_controller(controller, force=True)
    return True


def _deactivate_shared_mode(controller, clear_selection=True):
    """Commit the edited master back to both independent source chains."""
    state = _shared_state(controller)
    if not state:
        if clear_selection:
            controller[CONTROLLER_SELECTED_PATHS] = "[]"
        return False
    target = controller.mio3s_target
    if target is None:
        controller[CONTROLLER_SHARED_STATE] = ""
        return False

    was_edit = controller.mode == 'EDIT'
    context = bpy.context
    if was_edit:
        context.view_layer.objects.active = controller
        bpy.ops.object.mode_set(mode='OBJECT')

    master_data = _read_shared_master(controller)
    path_info = {int(item["id"]): item for item in _controller_paths(controller)}
    if master_data is not None:
        master, master_roundness = master_data
        frames = _path_frames(master)
        offsets_map = state.get("offsets", {})
        reversed_map = state.get("reversed", {})
        source_factors_map = state.get("source_factors", {})
        target_to_controller = controller.matrix_world.inverted_safe() @ target.matrix_world
        for path_id in state.get("ids", []):
            path_id = int(path_id)
            item = path_info.get(path_id)
            raw_offsets = offsets_map.get(str(path_id), [])
            source_factors = source_factors_map.get(str(path_id), [])
            if item is None or len(raw_offsets) != len(master) or len(source_factors) != len(item["splines"]):
                continue
            offsets = [Vector(value) for value in raw_offsets]
            shared_path = _path_from_shared(master, frames, offsets)
            points = [_sample_indexed(shared_path, factor) for factor in source_factors]
            roundness = [_sample_indexed(master_roundness, factor) for factor in source_factors]
            if bool(reversed_map.get(str(path_id), False)):
                points.reverse()
                roundness.reverse()
            for spline_index, coordinate, value in zip(item["splines"], points, roundness):
                spline = controller.data.splines[spline_index]
                bp = spline.bezier_points[0]
                bp.co = target_to_controller @ coordinate
                bp.radius = 1.0 + max(0.0, min(1.0, float(value)))
                spline.hide = False

    for spline_index in sorted((int(i) for i in state.get("master_splines", [])), reverse=True):
        try:
            controller.data.splines.remove(controller.data.splines[spline_index])
        except (IndexError, ReferenceError, RuntimeError, TypeError):
            pass
    controller[CONTROLLER_SHARED_STATE] = ""
    if clear_selection:
        controller[CONTROLLER_SELECTED_PATHS] = "[]"
    controller.data.update_tag()
    controller.update_tag(refresh={'DATA'})

    if was_edit:
        context.view_layer.objects.active = controller
        bpy.ops.object.mode_set(mode='EDIT')
        for path in _controller_paths(controller):
            for spline_index in path["splines"]:
                _set_point_selected(controller, spline_index, False)
    if target.mode != 'EDIT':
        _sync_controller(controller, force=True)
    _diag("Общий master закрыт: его форма записана в исходные цепочки, контроллеры снова независимы.")
    return True


def _align_pair(path_a, path_b):
    """Orient B so both open paths run in the same endpoint direction."""
    if len(path_a["points"]) < 2 or len(path_b["points"]) < 2:
        return None
    a = path_a["points"]
    b = path_b["points"]
    same = (a[0] - b[0]).length + (a[-1] - b[-1]).length
    reverse = (a[0] - b[-1]).length + (a[-1] - b[0]).length
    if reverse < same:
        return list(reversed(b)), list(reversed(path_b["roundness"])), True
    return list(b), list(path_b["roundness"]), False


def _sample_indexed(values, factor):
    """Linear interpolation in the shared path's stable 0..1 parameter space."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    position = max(0.0, min(1.0, float(factor))) * (len(values) - 1)
    left = int(position)
    right = min(len(values) - 1, left + 1)
    amount = position - left
    a = values[left]
    b = values[right]
    if isinstance(a, Vector) or isinstance(b, Vector):
        return Vector(a).lerp(Vector(b), amount)
    return float(a) * (1.0 - amount) + float(b) * amount


def _normalized_anchor_factors(points):
    cumulative = _cumulative_lengths(points)
    total = cumulative[-1] if cumulative else 0.0
    if total <= 1e-12:
        return [index / max(1, len(points) - 1) for index in range(len(points))]
    return [value / total for value in cumulative]


def _sample_anchor_values(values, factors, factor):
    """Interpolate per-anchor values at normalized arc-length positions."""
    if not values:
        return 0.5
    if len(values) == 1:
        return float(values[0])
    factor = max(0.0, min(1.0, float(factor)))
    lo = 0
    hi = len(factors) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if factors[mid] < factor:
            lo = mid + 1
        else:
            hi = mid
    right = max(1, lo)
    left = right - 1
    span = factors[right] - factors[left]
    amount = 0.0 if span <= 1e-12 else (factor - factors[left]) / span
    return float(values[left]) * (1.0 - amount) + float(values[right]) * amount


def _make_shared_pair(path_a, path_b):
    """Build a temporary common path, resampling both chains without requiring equal anchor counts."""
    aligned = _align_pair(path_a, path_b)
    if aligned is None:
        return None
    points_b_aligned, roundness_b_aligned, reversed_b = aligned
    points_a = [Vector(point) for point in path_a["points"]]
    points_b = [Vector(point) for point in points_b_aligned]
    roundness_a = list(path_a["roundness"])
    roundness_b = list(roundness_b_aligned)
    factors_a = _normalized_anchor_factors(points_a)
    factors_b = _normalized_anchor_factors(points_b)

    # A shared controller has one point count. Resample both source chains by
    # normalized arc length, while remembering each source anchor's parameter
    # so the original chains can be rebuilt at their own point counts on exit.
    count = max(2, len(points_a), len(points_b))
    sample_factors = [index / (count - 1) for index in range(count)]
    cumulative_a = _cumulative_lengths(points_a)
    cumulative_b = _cumulative_lengths(points_b)
    sampled_a = [_sample_by_factor(points_a, factor, cumulative_a) for factor in sample_factors]
    sampled_b = [_sample_by_factor(points_b, factor, cumulative_b) for factor in sample_factors]
    sampled_roundness_a = [_sample_anchor_values(roundness_a, factors_a, factor) for factor in sample_factors]
    sampled_roundness_b = [_sample_anchor_values(roundness_b, factors_b, factor) for factor in sample_factors]

    master = [(a + b) * 0.5 for a, b in zip(sampled_a, sampled_b)]
    frames = _path_frames(master)
    offsets_a = []
    offsets_b = []
    for index, (a, b) in enumerate(zip(sampled_a, sampled_b)):
        _p, tangent, normal, binormal = frames[index]
        offsets_a.append(Vector(((a - master[index]).dot(normal), (a - master[index]).dot(binormal), (a - master[index]).dot(tangent))))
        offsets_b.append(Vector(((b - master[index]).dot(normal), (b - master[index]).dot(binormal), (b - master[index]).dot(tangent))))
    return {
        "ids": (path_a["id"], path_b["id"]),
        "master": master,
        "roundness": [(a + b) * 0.5 for a, b in zip(sampled_roundness_a, sampled_roundness_b)],
        "frames": frames,
        "offsets": {path_a["id"]: offsets_a, path_b["id"]: offsets_b},
        "source_factors": {path_a["id"]: factors_a, path_b["id"]: factors_b},
        "reversed": {path_a["id"]: False, path_b["id"]: reversed_b},
    }


def _path_from_shared(master, frames, offsets):
    result = []
    for index, point in enumerate(master):
        _p, tangent, normal, binormal = frames[index]
        offset = offsets[index]
        result.append(Vector(point) + normal * offset.x + binormal * offset.y + tangent * offset.z)
    return result


def _sample_by_factor(points, factor, cumulative):
    if len(points) < 2:
        return Vector(points[0]) if points else Vector((0, 0, 0))
    factor = max(0.0, min(1.0, float(factor)))
    total = cumulative[-1]
    if total <= 1e-12:
        return Vector(points[0])
    distance = factor * total
    lo = 0
    hi = len(cumulative) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cumulative[mid] < distance:
            lo = mid + 1
        else:
            hi = mid
    right = max(1, lo)
    left = right - 1
    span = cumulative[right] - cumulative[left]
    t = 0.0 if span <= 1e-12 else (distance - cumulative[left]) / span
    return Vector(points[left]).lerp(Vector(points[right]), t)


def _assign_mesh_mapping(target, records, path_ids):
    """Assign a stable path id and Mio3 path factor to mesh vertices."""
    bm = bmesh.from_edit_mesh(target.data)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    path_layer = bm.verts.layers.int.get(PATH_LAYER)
    if path_layer is None:
        path_layer = bm.verts.layers.int.new(PATH_LAYER)
    factor_layer = bm.verts.layers.float.get(FACTOR_LAYER)
    if factor_layer is None:
        factor_layer = bm.verts.layers.float.new(FACTOR_LAYER)
    for record, path_id in zip(records, path_ids):
        vertices = record["vertex_indices"]
        factors = record["factors"]
        if len(vertices) != len(factors):
            raise ValueError("Количество вершин и параметров одной цепочки не совпадает.")
        for vertex_index, factor in zip(vertices, factors):
            if 0 <= vertex_index < len(bm.verts):
                vert = bm.verts[vertex_index]
                vert[path_layer] = int(path_id)
                vert[factor_layer] = max(0.0, min(1.0, float(factor)))
    bmesh.update_edit_mesh(target.data, loop_triangles=False, destructive=False)


def _snapshot_path_data(operator, target):
    target_inverse = target.matrix_world.inverted_safe()
    records = []
    for spline in getattr(operator, "_spline_datas", []):
        if spline.get("is_closed", False):
            _diag_once("closed_paths", "Замкнутые Path Deform цепочки пока пропускаются; поддерживаются открытые пути.")
            continue
        control_points = [target_inverse @ Vector(point) for point in spline.get("control_points", [])]
        vertex_indices = [int(index) for index in spline.get("vert_indices", [])]
        factors = [float(item["t"]) for item in spline.get("vertex_params", [])]
        if len(control_points) >= 2 and len(vertex_indices) == len(factors):
            records.append({
                "control_points": control_points,
                "vertex_indices": vertex_indices,
                "factors": factors,
            })
    if not records:
        return []
    return records


def _next_path_ids(target, count):
    first = max(1, int(target.get(CONTROLLER_PATH_COUNTER, 1)))
    ids = list(range(first, first + count))
    target[CONTROLLER_PATH_COUNTER] = first + count
    return ids


def _set_active_mode(context, obj, mode):
    if obj is None:
        raise RuntimeError("Целевой объект не найден.")
    for selected in tuple(context.selected_objects):
        if selected != obj:
            selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    if obj.mode != mode:
        bpy.ops.object.mode_set(mode=mode)


def _create_controller(context, target, records, segments, roundness):
    path_ids = _next_path_ids(target, len(records))
    _set_active_mode(context, target, 'EDIT')
    _assign_mesh_mapping(target, records, path_ids)
    _set_active_mode(context, target, 'OBJECT')

    curve_data = bpy.data.curves.new(f"{target.name}_Curve_Mesh_Controls", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.resolution_u = 1
    if hasattr(curve_data, "show_handles"):
        curve_data.show_handles = False
    curve_data.bevel_depth = 0.0
    curve_obj = bpy.data.objects.new(f"{target.name}_Curve_Mesh_Controls", curve_data)
    collection = target.users_collection[0] if target.users_collection else context.collection
    collection.objects.link(curve_obj)
    curve_obj.parent = target
    curve_obj.matrix_parent_inverse = Matrix.Identity(4)
    curve_obj.matrix_basis = Matrix.Identity(4)
    curve_obj.show_in_front = True
    curve_obj.display_type = 'WIRE'
    curve_obj.hide_render = True
    curve_obj.color = (0.12, 0.72, 1.0, 1.0)
    curve_obj[CONTROLLER_TAG] = True
    curve_obj[CONTROLLER_SEGMENTS] = max(1, int(segments))
    curve_obj[CONTROLLER_PATHS] = json.dumps([
        {"id": int(path_id), "splines": list(range(point_offset, point_offset + len(record["control_points"]))) }
        for point_offset, path_id, record in zip(
            [sum(len(item["control_points"]) for item in records[:i]) for i in range(len(records))],
            path_ids,
            records,
        )
    ], separators=(",", ":"))
    curve_obj[CONTROLLER_SIGNATURE] = ""
    curve_obj[CONTROLLER_MODE_SIGNATURE] = ""
    curve_obj[CONTROLLER_TOPOLOGY_SIGNATURE] = ""
    curve_obj.mio3s_target = target
    curve_obj.mio3s_live_link = True

    for record in records:
        for coordinate in record["control_points"]:
            spline = curve_data.splines.new('BEZIER')
            spline.bezier_points[0].co = coordinate
            spline.bezier_points[0].handle_left_type = 'VECTOR'
            spline.bezier_points[0].handle_right_type = 'VECTOR'
            spline.bezier_points[0].radius = 1.0 + max(0.0, min(1.0, float(roundness)))
            spline.bezier_points[0].select_control_point = False
            spline.bezier_points[0].select_left_handle = False
            spline.bezier_points[0].select_right_handle = False

    _set_active_mode(context, curve_obj, 'EDIT')
    for spline in curve_obj.data.splines:
        point = spline.bezier_points[0]
        point.select_control_point = False
        point.select_left_handle = False
        point.select_right_handle = False
    _sync_controller(curve_obj, force=True)
    _diag(f"Создан контроллер: независимых путей={len(records)}, опорных точек={sum(len(r['control_points']) for r in records)}; shared mode выключен до выделения двух целых путей.")
    return curve_obj


def _path_screen_positions(context, controller, path):
    result = []
    for spline_index in path["splines"]:
        try:
            point = controller.data.splines[spline_index].bezier_points[0]
            world = controller.matrix_world @ point.co
            screen = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world)
            if screen is None:
                result.append(None)
            else:
                result.append((float(screen.x), float(screen.y)))
        except (IndexError, ReferenceError, RuntimeError):
            result.append(None)
    return result


def _segment_distance_2d(point, start, end):
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-12:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    t = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared))
    closest = (start[0] + dx * t, start[1] + dy * t)
    return math.hypot(point[0] - closest[0], point[1] - closest[1])


def _nearest_curve_path(context, controller, mouse):
    """Pick the visible Mio3 Flex output curve, never the hidden controller polyline."""
    cache = _PATH_DRAW_CACHE.get(controller.as_pointer())
    if not cache:
        return None
    target = cache.get("target")
    if target is None:
        return None
    best = None
    for path_index, path_points in enumerate(cache.get("paths", [])):
        projected = []
        for coordinate in path_points:
            world = target.matrix_world @ Vector(coordinate)
            screen = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world)
            projected.append((float(screen.x), float(screen.y)) if screen is not None else None)
        for first, second in zip(projected[:-1], projected[1:]):
            if first is None or second is None:
                continue
            distance = _segment_distance_2d(mouse, first, second)
            if best is None or distance < best[0]:
                best = (distance, path_index)
    if best is None or best[0] > 12.0:
        return None

    if _shared_state(controller):
        shared_ids = set(int(value) for value in cache.get("shared_ids", ()))
        path_id = cache.get("path_ids", [])[best[1]] if best[1] < len(cache.get("path_ids", [])) else None
        if path_id in shared_ids:
            state = _shared_state(controller)
            return {"id": -1, "splines": [int(index) for index in state.get("master_splines", [])]}
    path_ids = cache.get("path_ids", [])
    if best[1] >= len(path_ids):
        return None
    wanted = int(path_ids[best[1]])
    return next((path for path in _controller_paths(controller) if int(path["id"]) == wanted), None)


def _nearest_anchor(context, controller, mouse):
    paths = _visible_selection_paths(controller)
    best = None
    for path in paths:
        for index, spline_index in enumerate(path["splines"]):
            try:
                point = controller.data.splines[spline_index].bezier_points[0]
                world = controller.matrix_world @ point.co
                screen = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, world)
                if screen is None:
                    continue
                distance = math.hypot(float(screen.x) - mouse[0], float(screen.y) - mouse[1])
                if best is None or distance < best[0]:
                    best = (distance, path, index, spline_index)
            except (IndexError, ReferenceError, RuntimeError):
                continue
    if best and best[0] <= 24.0:
        return best[1], best[2], best[3]
    return None


def _set_point_selected(controller, spline_index, selected):
    point = controller.data.splines[int(spline_index)].bezier_points[0]
    point.select_control_point = bool(selected)
    point.select_left_handle = False
    point.select_right_handle = False


class MIO3S_OT_select_linked_path(Operator):
    """L: select every anchor belonging to the controller path under the cursor."""
    bl_idname = "mio3s.select_linked_path"
    bl_label = "Select Linked Controller Path"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False) and obj.mode == 'EDIT'

    def invoke(self, context, event):
        controller = context.active_object
        mouse = (event.mouse_region_x, event.mouse_region_y)
        path = _nearest_curve_path(context, controller, mouse)
        if path is None:
            hit = _nearest_anchor(context, controller, mouse)
            path = hit[0] if hit is not None else None
        if path is None:
            self.report({'INFO'}, "Наведи курсор на видимую кривую Mio3 Flex или её anchor.")
            return {'CANCELLED'}
        point_positions = _path_screen_positions(context, controller, path)
        candidates = [
            (math.hypot(position[0] - mouse[0], position[1] - mouse[1]), index)
            for index, position in enumerate(point_positions)
            if position is not None
        ]
        _point_index = min(candidates)[1] if candidates else 0
        if int(path["id"]) == -1:
            _LAST_PICKED_ANCHOR[(controller.as_pointer(), -1)] = int(_point_index)
            if event.shift:
                _deactivate_shared_mode(controller, clear_selection=True)
            else:
                for spline_index in path["splines"]:
                    _set_point_selected(controller, spline_index, True)
            controller.data.update_tag()
            context.area.tag_redraw()
            return {'FINISHED'}
        path_id = int(path["id"])
        _LAST_PICKED_ANCHOR[(controller.as_pointer(), path_id)] = int(_point_index)
        try:
            selected_paths = [int(value) for value in json.loads(controller.get(CONTROLLER_SELECTED_PATHS, "[]"))]
        except (TypeError, ValueError, json.JSONDecodeError):
            selected_paths = []
        if event.shift and path_id in selected_paths:
            selected_paths.remove(path_id)
            for spline_index in path["splines"]:
                _set_point_selected(controller, spline_index, False)
        else:
            if not event.shift:
                for item in _controller_paths(controller):
                    for spline_index in item["splines"]:
                        _set_point_selected(controller, spline_index, False)
                selected_paths = []
            if path_id not in selected_paths:
                selected_paths.append(path_id)
            for spline_index in path["splines"]:
                _set_point_selected(controller, spline_index, True)
        controller[CONTROLLER_SELECTED_PATHS] = json.dumps(selected_paths, separators=(",", ":"))
        if len(selected_paths) == 2:
            _activate_shared_mode(controller, selected_paths)
        controller.data.update_tag()
        context.area.tag_redraw()
        return {'FINISHED'}


class MIO3S_OT_shortest_path_pick(Operator):
    """Ctrl-click: select the anchor range between a selected anchor and the clicked anchor."""
    bl_idname = "mio3s.shortest_path_pick"
    bl_label = "Select Shortest Controller Path"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False) and obj.mode == 'EDIT'

    def invoke(self, context, event):
        controller = context.active_object
        hit = _nearest_anchor(context, controller, (event.mouse_region_x, event.mouse_region_y))
        if hit is None:
            return {'CANCELLED'}
        path, clicked_index, _spline_index = hit
        selected_indices = []
        for index, spline_index in enumerate(path["splines"]):
            try:
                if _point_is_selected(controller.data.splines[spline_index].bezier_points[0]):
                    selected_indices.append(index)
            except (IndexError, ReferenceError):
                pass
        if not selected_indices:
            selected_indices = [clicked_index]
        remembered = _LAST_PICKED_ANCHOR.get((controller.as_pointer(), int(path["id"])))
        if remembered is not None and 0 <= remembered < len(path["splines"]):
            start = remembered
        elif selected_indices:
            start = min(selected_indices, key=lambda idx: abs(idx - clicked_index))
        else:
            start = clicked_index
        low, high = sorted((start, clicked_index))
        _LAST_PICKED_ANCHOR[(controller.as_pointer(), int(path["id"]))] = int(clicked_index)
        if not event.shift:
            for item in _visible_selection_paths(controller):
                for spline_index in item["splines"]:
                    _set_point_selected(controller, spline_index, False)
        for index in range(low, high + 1):
            _set_point_selected(controller, path["splines"][index], True)
        controller.data.update_tag()
        context.area.tag_redraw()
        return {'FINISHED'}


class MIO3S_OT_select_all_paths(Operator):
    """A: select all control anchors and mark all controller paths as selected."""
    bl_idname = "mio3s.select_all_paths"
    bl_label = "Select All Controller Paths"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False) and obj.mode == 'EDIT'

    def execute(self, context):
        controller = context.active_object
        state = _shared_state(controller)
        if state:
            paths = _visible_selection_paths(controller)
            for path in paths:
                for spline_index in path["splines"]:
                    _set_point_selected(controller, spline_index, True)
        else:
            paths = _controller_paths(controller)
            for path in paths:
                for spline_index in path["splines"]:
                    _set_point_selected(controller, spline_index, True)
            path_ids = [int(path["id"]) for path in paths]
            controller[CONTROLLER_SELECTED_PATHS] = json.dumps(path_ids, separators=(",", ":"))
            if len(path_ids) == 2:
                _activate_shared_mode(controller, path_ids)
        controller.data.update_tag()
        context.area.tag_redraw()
        return {'FINISHED'}


class MIO3S_OT_deselect_all_paths(Operator):
    """Alt+A: exit the temporary pair master and restore independent source paths."""
    bl_idname = "mio3s.deselect_all_paths"
    bl_label = "Deselect All Controller Paths"
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False) and obj.mode == 'EDIT'

    def execute(self, context):
        controller = context.active_object
        if _shared_state(controller):
            _deactivate_shared_mode(controller, clear_selection=True)
        else:
            for path in _controller_paths(controller):
                for spline_index in path["splines"]:
                    _set_point_selected(controller, spline_index, False)
            controller[CONTROLLER_SELECTED_PATHS] = "[]"
        controller.data.update_tag()
        context.area.tag_redraw()
        return {'FINISHED'}


def _register_keymaps():
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc is None:
        return
    km = kc.keymaps.new(name='Curve', space_type='EMPTY')
    item = km.keymap_items.new("mio3s.select_linked_path", 'L', 'PRESS')
    _KEYMAP_ITEMS.append((km, item))
    item = km.keymap_items.new("mio3s.select_linked_path", 'L', 'PRESS', shift=True)
    _KEYMAP_ITEMS.append((km, item))
    item = km.keymap_items.new("mio3s.shortest_path_pick", 'LEFTMOUSE', 'PRESS', ctrl=True)
    _KEYMAP_ITEMS.append((km, item))
    item = km.keymap_items.new("mio3s.select_all_paths", 'A', 'PRESS')
    _KEYMAP_ITEMS.append((km, item))
    item = km.keymap_items.new("mio3s.deselect_all_paths", 'A', 'PRESS', alt=True)
    _KEYMAP_ITEMS.append((km, item))


def _unregister_keymaps():
    for km, item in _KEYMAP_ITEMS:
        try:
            km.keymap_items.remove(item)
        except (ReferenceError, RuntimeError, ValueError):
            pass
    _KEYMAP_ITEMS.clear()


def _sync_controller(controller, force=False):
    global _SYNC_LOCK
    if _SYNC_LOCK or controller is None or controller.name not in bpy.data.objects:
        return False
    if not controller.get(CONTROLLER_TAG, False) or not controller.mio3s_live_link:
        return False
    target = controller.mio3s_target
    if target is None or target.type != 'MESH' or target.mode == 'EDIT':
        return False

    path_data = _read_path_data(controller)
    if not path_data:
        return False
    by_id = {path["id"]: path for path in path_data}
    shared_state = _shared_state(controller)
    shared_master_data = _read_shared_master(controller) if shared_state else None
    shared = None
    if shared_state and shared_master_data is not None:
        shared = {
            "ids": tuple(int(value) for value in shared_state["ids"]),
            "master": shared_master_data[0],
            "roundness": shared_master_data[1],
            "frames": _path_frames(shared_master_data[0]),
            "offsets": {
                int(path_id): [Vector(value) for value in values]
                for path_id, values in shared_state.get("offsets", {}).items()
            },
            "reversed": {int(path_id): bool(value) for path_id, value in shared_state.get("reversed", {}).items()},
        }

    signature_payload = {"paths": _path_signature(path_data)}
    if shared_master_data is not None:
        signature_payload["master"] = _path_signature([{"points": shared_master_data[0], "roundness": shared_master_data[1]}])
    current_signature = json.dumps(signature_payload, separators=(",", ":"))
    mode_signature = json.dumps(shared["ids"] if shared else [], separators=(",", ":"))
    topology_signature = json.dumps(_topology_signature(target.data))
    if not force and (
        current_signature == controller.get(CONTROLLER_SIGNATURE, "")
        and mode_signature == controller.get(CONTROLLER_MODE_SIGNATURE, "")
        and topology_signature == controller.get(CONTROLLER_TOPOLOGY_SIGNATURE, "")
    ):
        return False

    segments = max(1, int(controller.get(CONTROLLER_SEGMENTS, 10)))
    mesh = target.data
    path_attr = mesh.attributes.get(PATH_LAYER)
    factor_attr = mesh.attributes.get(FACTOR_LAYER)
    if path_attr is None or factor_attr is None:
        _diag_once("missing_mapping", "На Mesh не найдены атрибуты привязки пути. Пересоздай контроллер для этого Mesh.")
        return False

    paths_for_mesh = {}
    draw_paths_local = []
    draw_path_ids = []
    control_markers = []
    if shared is None:
        for path in path_data:
            points_world = [target.matrix_world @ point for point in path["points"]]
            sampled_world = _calc_mio3_spline(points_world, segments, path["roundness"])
            paths_for_mesh[path["id"]] = sampled_world
            draw_paths_local.append([tuple(target.matrix_world.inverted_safe() @ Vector(p)) for p in sampled_world])
            draw_path_ids.append(int(path["id"]))
    else:
        frames = shared["frames"]
        master_local = shared["master"]
        for path_id in shared["ids"]:
            offsets = shared["offsets"][path_id]
            points_local = _path_from_shared(master_local, frames, offsets)
            path = by_id[path_id]
            roundness = list(shared["roundness"])
            if shared["reversed"].get(path_id, False):
                points_local.reverse()
                roundness.reverse()
            points_world = [target.matrix_world @ point for point in points_local]
            sampled_world = _calc_mio3_spline(points_world, segments, roundness)
            paths_for_mesh[path_id] = sampled_world
            draw_paths_local.append([tuple(target.matrix_world.inverted_safe() @ Vector(p)) for p in sampled_world])
            draw_path_ids.append(int(path_id))
        for path in path_data:
            if path["id"] not in shared["ids"]:
                points_world = [target.matrix_world @ point for point in path["points"]]
                sampled_world = _calc_mio3_spline(points_world, segments, path["roundness"])
                paths_for_mesh[path["id"]] = sampled_world
                draw_paths_local.append([tuple(target.matrix_world.inverted_safe() @ Vector(p)) for p in sampled_world])
                draw_path_ids.append(int(path["id"]))
    
    target_inverse = target.matrix_world.inverted_safe()
    cumulative_by_id = {path_id: _cumulative_lengths(points) for path_id, points in paths_for_mesh.items()}
    _SYNC_LOCK = True
    try:
        changed = False
        for index, vertex in enumerate(mesh.vertices):
            if index >= len(path_attr.data) or index >= len(factor_attr.data):
                break
            path_id = int(path_attr.data[index].value)
            sampled = paths_for_mesh.get(path_id)
            if sampled is None:
                continue
            new_world = _sample_by_factor(sampled, factor_attr.data[index].value, cumulative_by_id[path_id])
            new_local = target_inverse @ new_world
            if (vertex.co - new_local).length_squared > 1e-14:
                vertex.co = new_local
                changed = True
        if changed:
            mesh.update()
            target.update_tag(refresh={'DATA'})
        _update_draw_cache(controller, target, draw_paths_local, control_markers, bool(shared), shared["ids"] if shared else (), draw_path_ids)
        controller[CONTROLLER_SIGNATURE] = current_signature
        controller[CONTROLLER_MODE_SIGNATURE] = mode_signature
        controller[CONTROLLER_TOPOLOGY_SIGNATURE] = topology_signature
        controller[CONTROLLER_ROUNDNESS_SIGNATURE] = json.dumps(_path_signature(path_data), separators=(",", ":"))
        return changed or force
    except (ReferenceError, RuntimeError, ValueError, IndexError, TypeError, AttributeError) as exc:
        _diag(f"Sync failed for {controller.name}: {type(exc).__name__}: {exc}")
        return False
    finally:
        _SYNC_LOCK = False


def _selected_for_path_point(controller, path, index):
    try:
        point = controller.data.splines[path["splines"][index]].bezier_points[0]
        return _point_is_selected(point)
    except (IndexError, ReferenceError):
        return False


def _cumulative_lengths(points):
    result = [0.0]
    for a, b in zip(points[:-1], points[1:]):
        result.append(result[-1] + (Vector(b) - Vector(a)).length)
    return result


def _update_draw_cache(controller, target, paths, markers, shared, shared_ids, path_ids):
    key = controller.as_pointer()
    _PATH_DRAW_CACHE[key] = {
        "controller": controller,
        "target": target,
        "paths": [list(path) for path in paths],
        "path_ids": [int(value) for value in path_ids],
        "markers": [(tuple(point), bool(selected)) for point, selected in markers],
        "shared": bool(shared),
        "shared_ids": tuple(shared_ids),
        "revision": int(_PATH_DRAW_CACHE.get(key, {}).get("revision", 0)) + 1,
    }
    _GPU_BATCH_CACHE.pop(key, None)


def _build_gpu_batches(cache):
    global _PATH_DRAW_SHADER, _POINT_DRAW_SHADER
    if _PATH_DRAW_SHADER is None:
        _PATH_DRAW_SHADER = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    if _POINT_DRAW_SHADER is None:
        _POINT_DRAW_SHADER = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")
    paths = [batch_for_shader(_PATH_DRAW_SHADER, "LINE_STRIP", {"pos": path}) for path in cache["paths"] if len(path) >= 2]
    markers = cache["markers"]
    normal = [point for point, selected in markers if not selected]
    selected = [point for point, is_selected in markers if is_selected]
    return {
        "paths": paths,
        "normal": batch_for_shader(_POINT_DRAW_SHADER, "POINTS", {"pos": normal}) if normal else None,
        "selected": batch_for_shader(_POINT_DRAW_SHADER, "POINTS", {"pos": selected}) if selected else None,
        "revision": cache["revision"],
    }


def _draw_live_paths():
    try:
        viewport_size = gpu.state.viewport_get()[2:]
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        for key, cache in tuple(_PATH_DRAW_CACHE.items()):
            controller = cache["controller"]
            target = cache["target"]
            try:
                if (
                    controller is None or target is None
                    or not controller.get(CONTROLLER_TAG, False)
                    or not controller.mio3s_live_link
                    or controller.mode != 'EDIT'
                    or not controller.visible_get()
                    or target.mode == 'EDIT'
                ):
                    continue
            except (ReferenceError, RuntimeError):
                continue
            batches = _GPU_BATCH_CACHE.get(key)
            if batches is None or batches["revision"] != cache["revision"]:
                batches = _build_gpu_batches(cache)
                _GPU_BATCH_CACHE[key] = batches
            gpu.matrix.push()
            try:
                gpu.matrix.multiply_matrix(target.matrix_world)
                if batches["paths"]:
                    _PATH_DRAW_SHADER.bind()
                    _PATH_DRAW_SHADER.uniform_float("viewportSize", viewport_size)
                    _PATH_DRAW_SHADER.uniform_float("lineWidth", 2.5 if cache["shared"] else 2.0)
                    _PATH_DRAW_SHADER.uniform_float("color", (0.12, 0.82, 1.0, 1.0) if cache["shared"] else (0.08, 0.70, 0.98, 1.0))
                    for batch in batches["paths"]:
                        batch.draw(_PATH_DRAW_SHADER)
                if batches["normal"] is not None:
                    _POINT_DRAW_SHADER.bind()
                    gpu.state.point_size_set(9.0)
                    _POINT_DRAW_SHADER.uniform_float("color", (0.02, 0.78, 0.92, 1.0))
                    batches["normal"].draw(_POINT_DRAW_SHADER)
                if batches["selected"] is not None:
                    _POINT_DRAW_SHADER.bind()
                    gpu.state.point_size_set(12.0)
                    _POINT_DRAW_SHADER.uniform_float("color", (1.0, 0.45, 0.04, 1.0))
                    batches["selected"].draw(_POINT_DRAW_SHADER)
            finally:
                gpu.matrix.pop()
    except (ReferenceError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        _diag_once("draw_error", f"Ошибка GPU отображения: {type(exc).__name__}: {exc}")
    finally:
        try:
            gpu.state.point_size_set(1.0)
            gpu.state.blend_set('NONE')
            gpu.state.depth_test_set('LESS_EQUAL')
        except (RuntimeError, AttributeError):
            pass


def _register_draw_handler():
    global _PATH_DRAW_HANDLER
    if _PATH_DRAW_HANDLER is None:
        _PATH_DRAW_HANDLER = bpy.types.SpaceView3D.draw_handler_add(_draw_live_paths, (), 'WINDOW', 'POST_VIEW')


def _unregister_draw_handler():
    global _PATH_DRAW_HANDLER, _PATH_DRAW_SHADER, _POINT_DRAW_SHADER
    if _PATH_DRAW_HANDLER is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_PATH_DRAW_HANDLER, 'WINDOW')
        except (ReferenceError, RuntimeError, ValueError):
            pass
        _PATH_DRAW_HANDLER = None
    _PATH_DRAW_SHADER = None
    _POINT_DRAW_SHADER = None
    _PATH_DRAW_CACHE.clear()
    _GPU_BATCH_CACHE.clear()


def _controllers():
    for obj in bpy.data.objects:
        if obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False):
            yield obj


def _live_update_timer():
    """Fast signature polling; mesh writes happen on Blender's main thread."""
    global _TIMER_REGISTERED
    if not _ADDON_ENABLED:
        _TIMER_REGISTERED = False
        return None
    if _SYNC_LOCK:
        return 0.01
    for controller in tuple(_controllers()):
        try:
            if not controller.mio3s_live_link or not controller.visible_get():
                continue
            if controller.mode != 'EDIT':
                # The selected-pair master remains stored while the controller
                # is temporarily outside Edit Mode. Alt+A / Shift+L explicitly
                # commits it back to the independent source chains.
                continue
            target = controller.mio3s_target
            if target is None or target.mode == 'EDIT':
                continue
            paths = _read_path_data(controller)
            if not paths:
                continue
            shared_state = _shared_state(controller)
            signature_payload = {"paths": _path_signature(paths)}
            shared_master_data = _read_shared_master(controller) if shared_state else None
            if shared_master_data is not None:
                signature_payload["master"] = _path_signature([{"points": shared_master_data[0], "roundness": shared_master_data[1]}])
            signature = json.dumps(signature_payload, separators=(",", ":"))
            mode_signature = json.dumps(shared_state["ids"] if shared_state else [], separators=(",", ":"))
            topology = json.dumps(_topology_signature(target.data))
            cache_missing = controller.as_pointer() not in _PATH_DRAW_CACHE
            if (
                cache_missing
                or signature != controller.get(CONTROLLER_SIGNATURE, "")
                or mode_signature != controller.get(CONTROLLER_MODE_SIGNATURE, "")
                or topology != controller.get(CONTROLLER_TOPOLOGY_SIGNATURE, "")
            ):
                _sync_controller(controller, force=True)
                _tag_redraw()
        except (ReferenceError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            _diag(f"Controller poll failed: {type(exc).__name__}: {exc}")
    return 0.015


def _tag_redraw():
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
    except (AttributeError, ReferenceError, RuntimeError):
        pass


def _undo_redo_refresh(_unused):
    """Undo restores mesh coordinates independently of our live preview cache."""
    if not _ADDON_ENABLED:
        return
    _PATH_DRAW_CACHE.clear()
    _GPU_BATCH_CACHE.clear()
    for controller in tuple(_controllers()):
        try:
            if controller.mio3s_target and controller.mio3s_target.mode != 'EDIT':
                controller[CONTROLLER_SIGNATURE] = ""
                controller[CONTROLLER_MODE_SIGNATURE] = ""
                controller[CONTROLLER_TOPOLOGY_SIGNATURE] = ""
        except (ReferenceError, RuntimeError):
            continue
    _tag_redraw()
    if not bpy.app.timers.is_registered(_post_undo_sync):
        bpy.app.timers.register(_post_undo_sync, first_interval=0.01)


def _post_undo_sync():
    if not _ADDON_ENABLED:
        return None
    for controller in tuple(_controllers()):
        try:
            if controller.mio3s_target and controller.mio3s_target.mode != 'EDIT':
                _sync_controller(controller, force=True)
        except (ReferenceError, RuntimeError, ValueError, TypeError):
            continue
    _tag_redraw()
    return None


def _queue_controller_creation(target_name, records, segments, roundness):
    def create_later():
        try:
            target = bpy.data.objects.get(target_name)
            if target is None:
                _diag(f"Mesh {target_name!r} больше не существует — контроллер не создан.")
                return None
            context = bpy.context
            _set_active_mode(context, target, 'EDIT')
            controller = _create_controller(context, target, records, segments, roundness)
            _diag(f"Готово: {controller.name}; теперь выбери целые пути через L и Shift+L.")
        except Exception as exc:
            _diag(f"Не удалось создать Curve Mesh Controller: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        return None
    if not bpy.app.timers.is_registered(create_later):
        bpy.app.timers.register(create_later, first_interval=0.1)


def _install_mio3_hook():
    _module, cls = _get_flex_class()
    if cls is None:
        return False
    if getattr(cls, "_mio3_flex_curve_mesh_lab_patched", False):
        return True
    original = cls.finish_deform

    def wrapped_finish(operator, context):
        target = context.active_object
        try:
            auto_create = bool(getattr(context.window_manager, "mio3s_auto_create_controller", True))
            records = _snapshot_path_data(operator, target) if auto_create and target and target.type == 'MESH' else []
            segments = max(1, int(getattr(operator, "_segments", 10)))
            # Mio3 Flex uses clamp in [1.0, 2.0]; our point-radius channel
            # stores clamp / 2 so _calc_mio3_spline reproduces the same value.
            roundness = max(0.0, min(1.0, float(getattr(operator, "clamp", 1.0)) / 2.0))
        except Exception:
            records = []
            segments = 10
            roundness = 0.5
            traceback.print_exc()
        result = original(operator, context)
        if records and target is not None and 'FINISHED' in result:
            _queue_controller_creation(target.name, records, segments, roundness)
        return result

    wrapped_finish.__name__ = "mio3_flex_curve_mesh_lab_finish_deform"
    cls.finish_deform = wrapped_finish
    cls._mio3_flex_curve_mesh_lab_original = original
    cls._mio3_flex_curve_mesh_lab_patched = True
    _PATCHED_CLASSES.append(cls)
    _diag(f"Hook Mio3 Flex установлен: {cls.__module__}.{cls.__name__}.finish_deform")
    return True


def _remove_mio3_hook():
    for cls in tuple(_PATCHED_CLASSES):
        original = getattr(cls, "_mio3_flex_curve_mesh_lab_original", None)
        if original is not None:
            cls.finish_deform = original
        for name in ("_mio3_flex_curve_mesh_lab_original", "_mio3_flex_curve_mesh_lab_patched"):
            if hasattr(cls, name):
                delattr(cls, name)
    _PATCHED_CLASSES.clear()


def _scan_hook_timer():
    if not _ADDON_ENABLED:
        return None
    if not _PATCHED_CLASSES:
        try:
            _install_mio3_hook()
        except Exception as exc:
            _diag(f"Hook scan: {type(exc).__name__}: {exc}")
    return 1.0


class OBJECT_OT_mio3s_sync_controller(Operator):
    bl_idname = "object.mio3s_sync_controller"
    bl_label = "Пересчитать Mesh"
    bl_description = "Принудительно пересчитать Mesh по текущим контроллерам Mio3 Flex"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False)

    def execute(self, context):
        controller = context.active_object
        if not _sync_controller(controller, force=True):
            self.report({'WARNING'}, "Не удалось пересчитать Mesh. Проверь связь и режим объекта.")
            return {'CANCELLED'}
        self.report({'INFO'}, "Mesh пересчитан по кривым Mio3 Flex.")
        return {'FINISHED'}


class OBJECT_OT_mio3s_select_controller(Operator):
    bl_idname = "object.mio3s_select_controller"
    bl_label = "Выбрать Curve-контроллер"
    bl_description = "Выбрать Curve-контроллер, связанный с активным Mesh"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'MESH' and any(c.mio3s_target == obj for c in _controllers())

    def execute(self, context):
        target = context.active_object
        linked = [c for c in _controllers() if c.mio3s_target == target and c.visible_get()]
        if not linked:
            self.report({'WARNING'}, "Контроллер не найден или скрыт в Outliner.")
            return {'CANCELLED'}
        bpy.ops.object.mode_set(mode='OBJECT') if target.mode != 'OBJECT' else None
        for obj in tuple(context.selected_objects):
            obj.select_set(False)
        for controller in linked:
            controller.select_set(True)
        context.view_layer.objects.active = linked[0]
        return {'FINISHED'}


class OBJECT_OT_mio3s_edit_target_mesh(Operator):
    bl_idname = "object.mio3s_edit_target_mesh"
    bl_label = "Редактировать Mesh"
    bl_description = "Переключиться на исходный Mesh для резки и изменения топологии"

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False) and obj.mio3s_target is not None

    def execute(self, context):
        controller = context.active_object
        target = controller.mio3s_target
        if controller.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        for selected in tuple(context.selected_objects):
            selected.select_set(False)
        target.select_set(True)
        context.view_layer.objects.active = target
        bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class OBJECT_OT_mio3s_remove_controller(Operator):
    bl_idname = "object.mio3s_remove_controller"
    bl_label = "Удалить контроллер"
    bl_description = "Удалить Curve-контроллер и его атрибуты привязки с Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'CURVE' and obj.get(CONTROLLER_TAG, False)

    def execute(self, context):
        controller = context.active_object
        if _shared_state(controller):
            _deactivate_shared_mode(controller, clear_selection=True)
        if controller.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        target = controller.mio3s_target
        if target and target.mode == 'OBJECT':
            path_ids = {int(item["id"]) for item in _controller_paths(controller)}
            path_attr = target.data.attributes.get(PATH_LAYER)
            if path_attr is not None:
                for value in path_attr.data:
                    if int(value.value) in path_ids:
                        value.value = 0
            remaining = [other for other in controllers_for_target(target) if other != controller]
            if not remaining:
                for layer_name in (PATH_LAYER, FACTOR_LAYER):
                    attr = target.data.attributes.get(layer_name)
                    if attr is not None:
                        target.data.attributes.remove(attr)
        bpy.data.objects.remove(controller, do_unlink=True)
        self.report({'INFO'}, "Curve-контроллер удалён.")
        return {'FINISHED'}


CLASSES = (
    MIO3S_OT_select_linked_path,
    MIO3S_OT_shortest_path_pick,
    MIO3S_OT_select_all_paths,
    MIO3S_OT_deselect_all_paths,
    OBJECT_OT_mio3s_sync_controller,
    OBJECT_OT_mio3s_select_controller,
    OBJECT_OT_mio3s_edit_target_mesh,
    OBJECT_OT_mio3s_remove_controller,
)


def register_classes():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister_classes():
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass


def register_handlers():
    global _ADDON_ENABLED, _TIMER_REGISTERED
    _ADDON_ENABLED = True
    _register_keymaps()
    _register_draw_handler()
    if not bpy.app.timers.is_registered(_live_update_timer):
        bpy.app.timers.register(_live_update_timer, first_interval=0.02, persistent=True)
    if not bpy.app.timers.is_registered(_scan_hook_timer):
        bpy.app.timers.register(_scan_hook_timer, first_interval=0.1, persistent=True)
    for handler_list in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_redo_refresh not in handler_list:
            handler_list.append(_undo_redo_refresh)
    _TIMER_REGISTERED = True
    _install_mio3_hook()


def unregister_handlers():
    global _ADDON_ENABLED, _TIMER_REGISTERED
    _ADDON_ENABLED = False
    for timer in (_live_update_timer, _scan_hook_timer, _post_undo_sync):
        try:
            if bpy.app.timers.is_registered(timer):
                bpy.app.timers.unregister(timer)
        except (ValueError, RuntimeError):
            pass
    for handler_list in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        if _undo_redo_refresh in handler_list:
            handler_list.remove(_undo_redo_refresh)
    _unregister_keymaps()
    _unregister_draw_handler()
    _remove_mio3_hook()
    _TIMER_REGISTERED = False


def get_live_link(self):
    return bool(self.get("mio3_flex_lab_live", True))


def set_live_link(self, value):
    self["mio3_flex_lab_live"] = bool(value)
    if value and self.get(CONTROLLER_TAG, False):
        _sync_controller(self, force=True)


def controllers_for_target(target):
    return [controller for controller in _controllers() if controller.mio3s_target == target]
