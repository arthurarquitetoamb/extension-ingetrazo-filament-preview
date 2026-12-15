"""Filament Preview: real-time PBR preview for IngeTrazo.

Filament is Google's real-time physically based rendering
engine, built to be embedded in another application. This
plugin exports the scene internally as glTF -- meshes and
face colours -- and opens it in the Filament viewer, so
the model can be orbited with presentation lighting while
modelling. It complements an offline renderer; it does
not replace the final render.

Outside the plugin, Filament itself must be present: the
viewer binary from a Filament release, on the PATH or
pointed to by the FILAMENT_VIEWER environment variable.
There is no pip package. When the viewer is not found,
the plugin still writes the glTF scene and says where,
instead of failing silently.

Install: copy this file into the IngeTrazo plugins folder
and restart IngeTrazo. The Filament Preview panel is
pinned in the plugins window from startup.

Tested on IngeTrazo 0.6.5.1 (Windows).

Copyright (C) 2026 Arthur and contributors.
SPDX-License-Identifier: GPL-3.0-or-later
"""

import binascii
import hashlib
import json
import math
import os
import platform
import sys
import tarfile
import threading
import urllib.request
import shutil
import struct
import subprocess
import time
import zlib

try:
    from PySide6.QtCore import QTimer
except Exception:
    QTimer = None

try:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage
except Exception:
    QBuffer = QByteArray = QIODevice = QImage = None

try:
    from PySide6.QtWidgets import (
        QComboBox, QHBoxLayout, QLabel, QPushButton,
        QVBoxLayout, QWidget,
    )
except Exception:
    QComboBox = QHBoxLayout = QLabel = None
    QPushButton = QVBoxLayout = QWidget = None

try:
    from PySide6.QtWidgets import QDoubleSpinBox
except Exception:
    QDoubleSpinBox = QComboBox

try:
    from tools.base import Tool
except Exception:
    Tool = object

try:
    from views.extension_api import ExtensionApp
except Exception:
    ExtensionApp = None

_layer_section_colors = {}

ENVIRONMENTS = {
    "Studio": "studio",
    "Exterior day": "day",
    "Interior": "interior",
    "Night": "night",
}


def _point(item):
    if item is None:
        return None
    if isinstance(item, (tuple, list)) and len(item) >= 3:
        return (float(item[0]), float(item[1]),
                float(item[2]))
    try:
        return (float(item.x()), float(item.y()),
                float(item.z()))
    except Exception:
        pass
    pos = getattr(item, "position", None)
    if pos is not None and pos is not item:
        return _point(pos)
    return None


def _face_points(face):
    raw = getattr(face, "vertices", None)
    if raw is None:
        raw = getattr(face, "loop", None)
    if raw is None:
        return []
    points = [_point(item) for item in list(raw)]
    return [p for p in points if p is not None]


def _face_color(face, group):
    attrs = getattr(face, "attrs", None) or {}
    color = attrs.get("color") if isinstance(attrs, dict) \
        else None
    if color is None:
        material = getattr(group, "material", None) or {}
        if isinstance(material, dict):
            color = material.get("color")
    if color is None:
        return (0.75, 0.77, 0.81)
    try:
        return tuple(max(0.0, min(1.0, float(v)))
                     for v in color[:3])
    except Exception:
        return (0.75, 0.77, 0.81)


def _triangulate(points):
    """Ear-clipping triangulation of a planar polygon.

    Fan triangulation of a concave face (a wall with a
    stair notch) creates giant triangles outside it.
    """
    count = len(points)
    if count < 3:
        return []
    if count == 3:
        return [(0, 1, 2)]
    # Project on the dominant plane.
    normal = [0.0, 0.0, 0.0]
    for i in range(count):
        a = points[i]
        b = points[(i + 1) % count]
        normal[0] += (a[1] - b[1]) * (a[2] + b[2])
        normal[1] += (a[2] - b[2]) * (a[0] + b[0])
        normal[2] += (a[0] - b[0]) * (a[1] + b[1])
    drop = max(range(3), key=lambda i: abs(normal[i]))
    axes = [i for i in range(3) if i != drop]
    pts = [(q[axes[0]], q[axes[1]]) for q in points]
    area = sum(pts[i][0] * pts[(i + 1) % count][1]
               - pts[(i + 1) % count][0] * pts[i][1]
               for i in range(count))
    order = list(range(count))
    if area < 0:
        order.reverse()

    def cross(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1])
                - (b[1] - a[1]) * (c[0] - a[0]))

    def inside(p, a, b, c):
        return (cross(a, b, p) > 1e-12
                and cross(b, c, p) > 1e-12
                and cross(c, a, p) > 1e-12)

    triangles = []
    guard = 0
    while len(order) > 3 and guard < count * count:
        guard += 1
        clipped = False
        for i in range(len(order)):
            prev = order[i - 1]
            curr = order[i]
            nxt = order[(i + 1) % len(order)]
            a, b, c = pts[prev], pts[curr], pts[nxt]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(inside(pts[j], a, b, c)
                   for j in order
                   if j not in (prev, curr, nxt)):
                continue
            triangles.append((prev, curr, nxt))
            del order[i]
            clipped = True
            break
        if not clipped:
            break
    if len(order) == 3:
        triangles.append(tuple(order))
    elif not triangles:
        triangles = [(0, i, i + 1)
                     for i in range(1, count - 1)]
    if area < 0:
        triangles = [(a, c, b) for a, b, c in triangles]
    return triangles


def _section_basis(normal):
    size = math.sqrt(sum(v * v for v in normal))
    if size < 1e-12:
        return None
    n = tuple(v / size for v in normal)
    axis = min(range(3), key=lambda i: abs(n[i]))
    seed = [0.0, 0.0, 0.0]
    seed[axis] = 1.0
    u = (seed[1] * n[2] - seed[2] * n[1],
         seed[2] * n[0] - seed[0] * n[2],
         seed[0] * n[1] - seed[1] * n[0])
    size = math.sqrt(sum(v * v for v in u))
    u = tuple(v / size for v in u)
    v = (n[1] * u[2] - n[2] * u[1],
         n[2] * u[0] - n[0] * u[2],
         n[0] * u[1] - n[1] * u[0])
    return n, u, v


def _loop_area(loop):
    return 0.5 * sum(
        loop[i][0] * loop[(i + 1) % len(loop)][1]
        - loop[(i + 1) % len(loop)][0] * loop[i][1]
        for i in range(len(loop)))


def _point_in_loop(point, loop):
    """True when strictly inside; boundary is not inside."""
    x, y = point[0], point[1]
    inside = False
    for i in range(len(loop)):
        a = loop[i]
        b = loop[(i + 1) % len(loop)]
        cross = ((b[0] - a[0]) * (y - a[1])
                 - (b[1] - a[1]) * (x - a[0]))
        if abs(cross) <= 1e-9 and (
                min(a[0], b[0]) - 1e-9 <= x
                <= max(a[0], b[0]) + 1e-9
                and min(a[1], b[1]) - 1e-9 <= y
                <= max(a[1], b[1]) + 1e-9):
            return False
        if (a[1] > y) != (b[1] > y):
            hit = a[0] + (y - a[1]) * (b[0] - a[0]) \
                / (b[1] - a[1])
            if x < hit:
                inside = not inside
    return inside


def _section_loops(segments, normal):
    """Closed contours formed by cut segments on a plane.

    Each loop is a list of (x, y, point3d) running counter
    clockwise seen from the removed side, so a cap built
    from it faces that side. Open chains (a single wall
    face, an image plane) never close and are dropped,
    which is what keeps the cap from spanning between
    separate objects the way a hull of all cut points did.
    """
    basis = _section_basis(normal)
    if basis is None:
        return []
    _n, u, v = basis
    nodes = {}
    neighbours = {}

    def node(point):
        key = tuple(round(float(c), 6) for c in point)
        if key not in nodes:
            nodes[key] = tuple(float(c) for c in point)
            neighbours[key] = set()
        return key

    for first, second in segments:
        a, b = node(first), node(second)
        if a != b:
            neighbours[a].add(b)
            neighbours[b].add(a)
    # Prune dangling ends until only closed contours stay.
    changed = True
    while changed:
        changed = False
        for key in list(neighbours):
            if len(neighbours[key]) < 2:
                for other in neighbours.pop(key, ()):
                    neighbours[other].discard(key)
                changed = True
    if not neighbours:
        return []

    def flat(key):
        point = nodes[key]
        return (sum(point[i] * u[i] for i in range(3)),
                sum(point[i] * v[i] for i in range(3)),
                point)

    def angle(a, b):
        pa, pb = flat(a), flat(b)
        return math.atan2(pb[1] - pa[1], pb[0] - pa[0])

    ordered = {key: sorted(others,
                           key=lambda o: angle(key, o))
               for key, others in neighbours.items()}
    visited = set()
    loops = []
    for start in list(neighbours):
        for nxt in ordered[start]:
            if (start, nxt) in visited:
                continue
            walk = [start]
            edge = (start, nxt)
            guard = 0
            while edge not in visited and guard <= len(
                    neighbours) * 4 + 4:
                visited.add(edge)
                guard += 1
                head = edge[1]
                walk.append(head)
                around = ordered[head]
                back = around.index(edge[0])
                edge = (head, around[(back - 1)
                                     % len(around)])
            if edge != (start, nxt) or len(walk) < 4:
                continue
            loop = [flat(key) for key in walk[:-1]]
            cleaned = []
            for item in loop:
                if not cleaned or abs(
                        item[0] - cleaned[-1][0]) > 1e-9 \
                        or abs(item[1]
                               - cleaned[-1][1]) > 1e-9:
                    cleaned.append(item)
            changed = True
            while changed and len(cleaned) > 3:
                changed = False
                for i in range(len(cleaned)):
                    a = cleaned[i - 1]
                    b = cleaned[i]
                    c = cleaned[(i + 1) % len(cleaned)]
                    cross = ((b[0] - a[0]) * (c[1] - b[1])
                              - (b[1] - a[1])
                              * (c[0] - b[0]))
                    if abs(cross) <= 1e-9:
                        del cleaned[i]
                        changed = True
                        break
            if len(cleaned) >= 3 \
                    and _loop_area(cleaned) > 1e-9:
                loops.append(cleaned)
    return loops


def _segments_cross(a, b, c, d):
    def cross(o, p, q):
        return ((p[0] - o[0]) * (q[1] - o[1])
                - (p[1] - o[1]) * (q[0] - o[0]))
    first = cross(a, b, c) * cross(a, b, d)
    second = cross(c, d, a) * cross(c, d, b)
    return first < -1e-12 and second < -1e-12


def _triangulate_cap(outer, holes):
    """Ear-clip one contour, bridging any holes into it."""
    polygon = list(outer)
    for hole in holes:
        hole = list(hole)
        if _loop_area(hole) > 0:
            hole.reverse()
        best = None
        for i, a in enumerate(polygon):
            for j, b in enumerate(hole):
                middle = ((a[0] + b[0]) / 2.0,
                          (a[1] + b[1]) / 2.0)
                if not _point_in_loop(middle, outer):
                    continue
                blocked = False
                for ring in (polygon, hole):
                    for k in range(len(ring)):
                        c = ring[k]
                        d = ring[(k + 1) % len(ring)]
                        if _segments_cross(a, b, c, d):
                            blocked = True
                            break
                    if blocked:
                        break
                if blocked:
                    continue
                dist = (a[0] - b[0]) ** 2 \
                    + (a[1] - b[1]) ** 2
                if best is None or dist < best[0]:
                    best = (dist, i, j)
        if best is None:
            continue
        _dist, i, j = best
        rotated = hole[j:] + hole[:j]
        polygon = (polygon[:i + 1] + rotated
                   + [hole[j], polygon[i]]
                   + polygon[i + 1:])

    def cross(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1])
                - (b[1] - a[1]) * (c[0] - a[0]))

    def inside(point, a, b, c):
        return (cross(a, b, point) > 1e-12
                and cross(b, c, point) > 1e-12
                and cross(c, a, point) > 1e-12)

    order = list(range(len(polygon)))
    triangles = []
    guard = 0
    while len(order) > 3 and guard < len(polygon) ** 2 + 4:
        guard += 1
        clipped = False
        for i in range(len(order)):
            prev = order[i - 1]
            curr = order[i]
            nxt = order[(i + 1) % len(order)]
            a, b, c = (polygon[prev], polygon[curr],
                       polygon[nxt])
            if cross(a, b, c) <= 1e-12:
                continue
            if any(inside(polygon[j], a, b, c)
                   for j in order
                   if j not in (prev, curr, nxt)):
                continue
            triangles.append((a[2], b[2], c[2]))
            del order[i]
            clipped = True
            break
        if not clipped:
            break
    if len(order) == 3:
        a, b, c = (polygon[j] for j in order)
        if cross(a, b, c) > 1e-12:
            triangles.append((a[2], b[2], c[2]))
    return triangles


def _cap_triangles(segments, normal):
    """Section fill triangles for every closed contour.

    Contours nested at odd depth are holes in the contour
    around them (a cut pipe stays hollow); contours at
    even depth are filled, each on its own, so separate
    objects never share a spanning triangle.
    """
    loops = _section_loops(segments, normal)
    depths = []
    for loop in loops:
        depth = sum(1 for other in loops
                    if other is not loop
                    and _point_in_loop(loop[0], other))
        depths.append(depth)
    triangles = []
    for index, loop in enumerate(loops):
        if depths[index] % 2:
            continue
        holes = []
        for other_index, other in enumerate(loops):
            if depths[other_index] != depths[index] + 1:
                continue
            if not _point_in_loop(other[0], loop):
                continue
            parents = [candidate for candidate in loops
                       if candidate is not other
                       and _point_in_loop(other[0],
                                          candidate)]
            if parents and min(
                    parents, key=lambda ring: abs(
                        _loop_area(ring))) is loop:
                holes.append(other)
        triangles.extend(_triangulate_cap(loop, holes))
    return triangles


def collect_triangles(scene):
    """Scene as (colour, vertices, triangles) buckets."""
    buckets = {}
    seen_faces = set()
    registry = {}
    try:
        store = (getattr(scene, "plugin_data", None)
                 or {}).get("reflective_materials") or {}
        for mat_name, entry in store.items():
            color = entry.get("color")
            if color:
                label = str(mat_name).lower()
                if entry.get("finish"):
                    label += " " + str(entry["finish"])
                if entry.get("reflectivity"):
                    label += " reflectivity %.2f" % float(
                        entry["reflectivity"])
                registry[tuple(round(float(c), 4)
                               for c in color[:3])] = label
    except Exception:
        pass
    try:
        for mat_name, material in (
                getattr(scene, "materials", None)
                or {}).items():
            mat_color = getattr(material, "color", None)
            if mat_color:
                finish = getattr(material, "finish", None)
                render = getattr(material, "render", None)
                reflectivity = 0.0
                if isinstance(render, dict):
                    finish = finish or render.get("finish")
                    reflectivity = render.get(
                        "reflectivity", 0.0)
                label = str(mat_name).lower()
                if finish:
                    label += " " + str(finish)
                if reflectivity:
                    label += " reflectivity %.2f" % float(
                        reflectivity)
                registry[tuple(round(float(c), 4)
                               for c in mat_color[:3])] = label
    except Exception:
        registry = {}
    try:
        store = (getattr(scene, "plugin_data", None)
                 or {}).get("reflective_materials") or {}
        for mat_name, entry in store.items():
            color = entry.get("color")
            if color:
                label = str(mat_name).lower()
                if entry.get("finish"):
                    label += " " + str(entry["finish"])
                if entry.get("reflectivity"):
                    label += " reflectivity %.2f" % float(
                        entry["reflectivity"])
                registry[tuple(round(float(c), 4)
                               for c in color[:3])] = label
    except Exception:
        pass

    marker_centres = []
    for _group in list(getattr(scene, "groups", None) or []):
        if str(getattr(_group, "name", "")).startswith(
                "FIL Light"):
            _pts = []
            for _face in list(getattr(
                    getattr(_group, "mesh", None),
                    "faces", None) or []):
                _pts.extend(_face_points(_face))
            if _pts:
                marker_centres.append(tuple(
                    sum(q[i] for q in _pts) / len(_pts)
                    for i in range(3)))

    def walk(group, depth=0):
        if str(getattr(group, "name", "")).startswith(
                "FIL Light"):
            return
        if group is None or depth > 16:
            return
        if getattr(group, "hidden", False):
            return
        mesh = getattr(group, "mesh", None)
        for face in list(getattr(mesh, "faces", None) or []):
            points = _face_points(face)
            xform = getattr(group, "xform", None)
            if xform is not None and points:
                try:
                    from PySide6.QtGui import QVector3D
                    points = [_point(xform.map(
                        QVector3D(*point))) or point
                        for point in points]
                except Exception:
                    pass
            if len(points) < 3:
                continue
            # Light markers never render as geometry.
            if any(all(abs(q[i] - centre[i]) < 0.2
                       for i in range(3))
                   for q in points
                   for centre in marker_centres):
                continue
            face_key = tuple(
                tuple(round(v, 6) for v in point)
                for point in points)
            if face_key in seen_faces:
                continue
            seen_faces.add(face_key)
            color = _face_color(face, group)
            attrs = getattr(face, "attrs", None) or {}
            texture = attrs.get("texture") \
                if isinstance(attrs, dict) else None
            alpha = 1.0
            if isinstance(attrs, dict):
                for name in ("alpha", "opacity",
                             "transparency"):
                    if name in attrs:
                        alpha = float(attrs[name])
                        if name == "transparency":
                            alpha = 1.0 - alpha
                        break
            tex_path = None
            sw = sh = 1.0
            if isinstance(texture, dict):
                tex_path = texture.get("path")
                sw = float(texture.get("sw") or 1.0)
                sh = float(texture.get("sh") or 1.0)
            face_finish = ""
            if isinstance(attrs, dict):
                face_finish = str(attrs.get("finish")
                                  or attrs.get("mat")
                                  or "").lower()
                if attrs.get("reflectivity"):
                    face_finish += " reflectivity %.2f" % float(
                        attrs["reflectivity"])
                if not face_finish:
                    face_finish = registry.get(
                        tuple(round(float(c), 4)
                              for c in color), "")
                    if not face_finish and registry:
                        # Viewport lightening shifts the
                        # colour; match the nearest stored
                        # colour instead of an exact one.
                        nearest = min(
                            registry.items(),
                            key=lambda item: sum(
                                (float(color[i]) - item[0][i])
                                ** 2 for i in range(3)))
                        distance = sum(
                            (float(color[i]) - nearest[0][i])
                            ** 2 for i in range(3)) ** 0.5
                        if distance < 0.35:
                            face_finish = nearest[1]
                if not face_finish:
                    if tex_path:
                        face_finish = str(tex_path).replace(
                            "\\", "/").rsplit("/", 1)[-1].lower()
                    else:
                        face_finish = "colour %s" % (
                            tuple(round(c, 2)
                                  for c in color),)
            key = (color, tex_path, round(alpha, 3),
                   face_finish,
                   getattr(group, "layer", None))
            vertices, triangles, uvs, normals = \
                buckets.setdefault(key, ([], [], [], []))
            base = len(vertices)
            vertices.extend(points)
            # Smooth normals where IngeTrazo has them,
            # flat face normal otherwise.
            face_normals = None
            try:
                from formats.meshexport import SmoothNormals
                smoother = SmoothNormals()
                corners = smoother.corners(face)
                flat = smoother.flat(face)
                face_normals = []
                for point in points:
                    n = corners.get(tuple(point), flat) \
                        if corners else flat
                    face_normals.append(
                        (n.x(), n.y(), n.z()))
            except Exception:
                face_normals = None
            if not face_normals or len(face_normals) != len(points):
                a, b, c = points[0], points[1], points[2]
                ux, uy, uz = (b[0]-a[0], b[1]-a[1],
                              b[2]-a[2])
                vx, vy, vz = (c[0]-a[0], c[1]-a[1],
                              c[2]-a[2])
                nx, ny, nz = (uy*vz-uz*vy, uz*vx-ux*vz,
                              ux*vy-uy*vx)
                size = (nx*nx + ny*ny + nz*nz) ** 0.5 or 1.0
                face_normals = [(nx/size, ny/size, nz/size)] \
                    * len(points)
            normals.extend(face_normals)
            face_uvs = None
            if isinstance(texture, dict):
                try:
                    raw = list(getattr(face, "vertices", [])
                               or [])
                    if texture.get("uvw"):
                        from core.texture import affine_uv
                        face_uvs = affine_uv(
                            texture["uvw"], raw)
                        # A picture billboard map can be
                        # centred (-0.5..0.5); shift a
                        # full-image span back to 0..1.
                        if face_uvs and str(
                                texture.get("path", "")
                                ).lower().endswith(".png"):
                            us = [uv[0] for uv in face_uvs]
                            vs = [uv[1] for uv in face_uvs]
                            if abs(max(us) - min(us)
                                   - 1.0) < 0.01 and abs(
                                    max(vs) - min(vs)
                                    - 1.0) < 0.01:
                                face_uvs = [
                                    (u - min(us),
                                     v - min(vs))
                                    for u, v in face_uvs]
                    elif str(texture.get("path", "")).lower(
                            ).endswith(".png"):
                        # A picture billboard: map the
                        # whole image onto the face.
                        spans = [max(q[i] for q in points)
                                 - min(q[i] for q in points)
                                 for i in range(3)]
                        # U runs horizontally, V up (Z)
                        # on a standing picture.
                        if spans[2] > 1e-9:
                            u_axis = 0 if spans[0] >= spans[1] \
                                else 1
                            axes = [u_axis, 2]
                        else:
                            axes = sorted(
                                range(3),
                                key=lambda i: spans[i],
                                reverse=True)[:2]
                        low = [min(q[i] for q in points)
                               for i in axes]
                        span = [max(q[i] for q in points)
                                - low[k]
                                for k, i in enumerate(axes)]
                        face_uvs = [(
                            (q[axes[0]] - low[0]) / span[0]
                            if span[0] > 1e-9 else 0.0,
                            (q[axes[1]] - low[1]) / span[1]
                            if span[1] > 1e-9 else 0.0)
                            for q in points]
                    else:
                        from core.texture import planar_uv
                        from PySide6.QtGui import QVector3D
                        a, b, c = points[0], points[1], points[2]
                        ux, uy, uz = (b[0]-a[0], b[1]-a[1],
                                      b[2]-a[2])
                        vx, vy, vz = (c[0]-a[0], c[1]-a[1],
                                      c[2]-a[2])
                        normal = QVector3D(
                            uy*vz-uz*vy, uz*vx-ux*vz,
                            ux*vy-uy*vx)
                        face_uvs = planar_uv(
                            normal, raw, sw, sh,
                            float(texture.get("rot", 0.0)))
                except Exception:
                    face_uvs = None
            if face_uvs and len(face_uvs) == len(points):
                uvs.extend((float(u), 1.0 - float(v))
                           for u, v in face_uvs)
            else:
                uvs.extend((0.0, 0.0) for _ in points)
            for a, b, c in _triangulate(points):
                triangles.append((base + a, base + b,
                                  base + c))
        for child in list(getattr(group, "children", None)
                          or []):
            walk(child, depth + 1)

    world_faces = None
    try:
        from formats.meshexport import world_faces_painted
        world_faces = list(world_faces_painted(scene))
    except Exception:
        world_faces = None
    for group in list(getattr(scene, "groups", None)
                      or []):
        walk(group)
    if world_faces:
        class _Holder(object):
            pass
        for face, attrs in world_faces:
            holder = _Holder()
            holder.mesh = _Holder()
            holder.mesh.faces = [face]
            holder.children = []
            holder.hidden = False
            holder.material = None
            saved = getattr(face, "attrs", None)
            try:
                face.attrs = attrs
            except Exception:
                pass
            walk(holder)
            try:
                face.attrs = saved
            except Exception:
                pass
        # Classic groups can be missed by the world-face
        # path (a single textured billboard face, say);
        # walk them too, duplicates are skipped above.
        for group in list(getattr(scene, "groups", None)
                          or []):
            if getattr(group, "xform", None) is None:
                walk(group)
    else:
        for group in list(getattr(scene, "groups", None)
                          or []):
            walk(group)
    loose = getattr(scene, "loose_mesh", None)
    if loose is not None:
        class _Loose(object):
            pass
        holder = _Loose()
        holder.mesh = loose
        holder.children = []
        holder.hidden = False
        holder.material = None
        walk(holder)
    # Image planes (imported PNG figures) live on groups
    # as ImagePlane objects, not as faces.
    def add_images(groups):
        for group in groups or []:
            for image in getattr(group, "images", None) or []:
                try:
                    corners = image.corners()
                    # Moving the figure changes the group
                    # transform, not the image corners.
                    xform = getattr(group, "xform", None)
                    if xform is not None:
                        try:
                            corners = [xform.map(c)
                                       for c in corners]
                        except Exception:
                            pass
                    points = [_point(c) for c in corners]
                    points = [pt for pt in points if pt]
                    if len(points) < 4:
                        continue
                    key = ((1.0, 1.0, 1.0),
                           getattr(image, "path", None),
                           float(getattr(image, "opacity", 1.0)
                                 or 1.0),
                           "image plane")
                    bucket = buckets.setdefault(
                        key, ([], [], [], []))
                    verts, tris, uvs, normals = bucket
                    base = len(verts)
                    verts.extend(points[:4])
                    uvs.extend([(0.0, 1.0), (1.0, 1.0),
                                (1.0, 0.0), (0.0, 0.0)])
                    normal = _point(getattr(image, "normal",
                                            None)) or (0, 1, 0)
                    normals.extend([normal] * 4)
                    tris.extend([(base, base + 1, base + 2),
                                 (base, base + 2, base + 3)])
                except Exception:
                    continue
            add_images(getattr(group, "children", None))

    add_images(getattr(scene, "groups", None))
    # Section planes clip triangles exactly
    # (Sutherland-Hodgman against each active plane).
    try:
        planes = [pl for pl in list(
            getattr(scene, "section_planes", None) or [])
            if getattr(pl, "active", True)]
        class _Plane(object):
            pass
        for box in list(getattr(scene, "section_boxes",
                                None) or []):
            if not getattr(box, "active", True):
                continue
            lo = _point(getattr(box, "lo", None))
            hi = _point(getattr(box, "hi", None))
            if not lo or not hi:
                continue
            for axis in range(3):
                for value, sign in ((lo[axis], -1.0),
                                    (hi[axis], 1.0)):
                    plane = _Plane()
                    normal = [0.0, 0.0, 0.0]
                    normal[axis] = sign
                    plane.normal = tuple(normal)
                    point = [0.0, 0.0, 0.0]
                    point[axis] = value
                    plane.point = tuple(point)
                    plane.is_box = True
                    plane.fill = getattr(box, "fill", True)
                    planes.append(plane)
        for plane in planes:
            normal = _point(getattr(plane, "normal", None))
            origin = _point(getattr(plane, "point", None))
            if not normal or not origin:
                continue
            # Cut segments from every bucket close the
            # contours of this plane; the cap added after
            # the clip is itself clipped by later planes,
            # so a section box caps each of its faces.
            segments = {}
            fill_on = getattr(plane, "fill", True) is not False
            for key in list(buckets):
                verts, tris, uvs, normals = buckets[key]
                new_verts, new_uvs, new_normals = [], [], []
                new_tris = []
                def dist(point):
                    return sum((point[axis] - origin[axis])
                               * normal[axis]
                               for axis in range(3))
                for tri in tris:
                    poly = [(verts[i], uvs[i], normals[i])
                            for i in tri]
                    clipped = []
                    for index in range(len(poly)):
                        cur = poly[index]
                        prev = poly[index - 1]
                        d_cur, d_prev = dist(cur[0]), dist(prev[0])
                        if d_cur <= 0:
                            if d_prev > 0:
                                t = d_prev / (d_prev - d_cur)
                                clipped.append(tuple(
                                    tuple(prev[k][axis] + t * (
                                        cur[k][axis]
                                        - prev[k][axis])
                                        for axis in range(
                                            len(prev[k])))
                                    for k in range(3)))
                            clipped.append(cur)
                        elif d_prev <= 0:
                            t = d_prev / (d_prev - d_cur)
                            clipped.append(tuple(
                                tuple(prev[k][axis] + t * (
                                    cur[k][axis]
                                    - prev[k][axis])
                                    for axis in range(
                                        len(prev[k])))
                                for k in range(3)))
                    if fill_on and len(key) > 3 \
                            and key[3] != "image plane" \
                            and any(dist(item[0]) > 1e-7
                                    for item in poly):
                        for index in range(len(clipped)):
                            first = clipped[index - 1][0]
                            second = clipped[index][0]
                            if abs(dist(first)) <= 1e-6 \
                                    and abs(dist(second)) \
                                    <= 1e-6 and sum(
                                        (first[axis]
                                         - second[axis]) ** 2
                                        for axis in range(3)) \
                                    > 1e-18:
                                segments.setdefault(key, []).append(
                                    (first, second))
                    for index in range(1, len(clipped) - 1):
                        base = len(new_verts)
                        for vertex, uv, normal_v in (
                                clipped[0], clipped[index],
                                clipped[index + 1]):
                            new_verts.append(vertex)
                            new_uvs.append(uv)
                            new_normals.append(normal_v)
                        new_tris.append((base, base + 1,
                                         base + 2))
                buckets[key] = (new_verts, new_tris,
                                new_uvs, new_normals)
            all_segments = []
            segment_layers = []
            for seg_key, seg_list in segments.items():
                layer_name = seg_key[4] if len(seg_key) > 4 \
                    else None
                for segment in seg_list:
                    all_segments.append(segment)
                    segment_layers.append(layer_name)
            # Cap per original layer: segments keep the
            # layer of the object they were cut from.
            cap = []
            cap_layers = []
            by_layer = {}
            for segment, layer_name in zip(
                    all_segments, segment_layers):
                by_layer.setdefault(layer_name, []).append(
                    segment)
            for layer_name, layer_segments in \
                    by_layer.items():
                for triangle in _cap_triangles(
                        layer_segments, normal):
                    cap.append(triangle)
                    cap_layers.append(layer_name)
            layer_fill = {}
            for layer in list(getattr(scene, "layers", None)
                              or []):
                colour = getattr(layer, "hatch_color", None) \
                    or getattr(layer, "color", None)
                if colour:
                    layer_fill[getattr(layer, "name", None)] = \
                        tuple(float(v) for v in colour[:3])
            layer_fill.update(_layer_section_colors)
            layer_hatch = {}
            for layer in list(getattr(scene, "layers", None)
                              or []):
                layer_hatch[getattr(layer, "name", None)] = (
                    getattr(layer, "hatch", None) or "diagonal",
                    float(getattr(layer, "hatch_angle", 0.0)
                          or 0.0),
                    float(getattr(layer, "hatch_scale", 1.0)
                          or 1.0),
                    bool(getattr(layer, "hatch_cross", False)),
                    getattr(layer, "hatch_ground", None))
            basis = _section_basis(normal)
            cap_normal = basis[0] if basis else normal
            for triangle, cap_layer in zip(cap, cap_layers):
                hatch_info = ("diagonal", 0.0, 1.0, False, None)
                centre = tuple(sum(q[axis] for q in triangle)
                               / 3.0 for axis in range(3))
                fill = (0.35, 0.37, 0.41)
                fill = layer_fill.get(cap_layer, fill)
                hatch_info = layer_hatch.get(
                    cap_layer,
                    ("diagonal", 0.0, 1.0, False, None))
                cap_key = ((1.0, 1.0, 1.0),
                           "hatch:%s:%s:%s:%s:%s" % (
                               hatch_info[0], hatch_info[1],
                               hatch_info[2], hatch_info[3],
                               ",".join(str(round(c, 3))
                                        for c in fill)
                               + ";"
                               + ",".join(str(round(c, 3))
                                          for c in (
                                              hatch_info[4]
                                              or (1.0, 1.0, 1.0)))),
                           1.0, "section fill", cap_layer)
                cverts, ctris, cuvs, cnormals = \
                    buckets.setdefault(cap_key,
                                       ([], [], [], []))
                base = len(cverts)
                cverts.extend(triangle)
                axes = [axis for axis in range(3)
                        if abs(normal[axis]) < 0.9][:2]
                cuvs.extend([(q[axes[0]] * 2.2857 / max(hatch_info[2], 0.01),
                              q[axes[1]] * 2.2857 / max(hatch_info[2], 0.01))
                             for q in triangle])
                cnormals.extend([cap_normal] * 3)
                ctris.append((base, base + 1, base + 2))
    except Exception:
        pass
    return [(key, verts, tris, uvs, normals)
            for key, (verts, tris, uvs, normals)
            in buckets.items() if tris]


def _normal(a, b, c):
    ux, uy, uz = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    vx, vy, vz = (c[0] - a[0], c[1] - a[1], c[2] - a[2])
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    size = math.sqrt(nx * nx + ny * ny + nz * nz)
    if size < 1e-12:
        return (0.0, 0.0, 1.0)
    return (nx / size, ny / size, nz / size)


def _png_bytes(width, height, rows):
    """Encode RGBA rows (top first) as PNG bytes."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I",
                              binascii.crc32(kind + data)
                              & 0xFFFFFFFF))
    raw = b"".join(b"\x00" + row for row in rows)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR",
                    struct.pack(">IIBBBBB", width, height,
                                8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b""))


def _bmp_to_png(data):
    """Convert an uncompressed 24/32-bit BMP to PNG."""
    if len(data) < 54 or data[:2] != b"BM":
        return None
    offset = struct.unpack_from("<I", data, 10)[0]
    header = struct.unpack_from("<I", data, 14)[0]
    if header < 40:
        return None
    width, height = struct.unpack_from("<ii", data, 18)
    planes, bpp = struct.unpack_from("<HH", data, 26)
    compression = struct.unpack_from("<I", data, 30)[0]
    if (width <= 0 or height == 0 or planes != 1
            or bpp not in (24, 32) or compression != 0):
        return None
    top_down = height < 0
    height = abs(height)
    stride = ((width * bpp + 31) // 32) * 4
    if offset + stride * height > len(data):
        return None
    rows = []
    for y in range(height):
        src_y = y if top_down else height - 1 - y
        start = offset + src_y * stride
        row = bytearray()
        for x in range(width):
            pos = start + x * (bpp // 8)
            blue, green, red = data[pos:pos + 3]
            alpha = data[pos + 3] if bpp == 32 else 255
            row.extend((red, green, blue, alpha))
        rows.append(bytes(row))
    return _png_bytes(width, height, rows)


def _qt_to_png(path):
    """Convert any Qt-readable image (WebP, TIFF, GIF,
    BMP, ...) to PNG bytes, or return None."""
    if QImage is None:
        return None
    try:
        image = QImage(str(path))
        if image.isNull():
            return None
        array = QByteArray()
        buffer = QBuffer(array)
        mode = getattr(QIODevice, "WriteOnly", None)
        if mode is None:
            mode = QIODevice.OpenModeFlag.WriteOnly
        if not buffer.open(mode):
            return None
        saved = image.save(buffer, "PNG")
        buffer.close()
        if not saved:
            return None
        data = bytes(array)
        return data if data.startswith(b"\x89PNG") else None
    except Exception:
        return None


def _embedded_image(tex_path):
    """Return (data, mime) safe to embed in glTF, or None.

    glTF images must be PNG or JPEG. The format is sniffed
    from the bytes, never from the extension: a PNG named
    .jpg embeds as PNG. Anything else (WebP, BMP, TIFF,
    GIF) is converted to PNG through Qt when available,
    with a pure-Python BMP fallback. An image that cannot
    be converted is left out -- the face keeps its colour
    -- instead of being mislabelled as JPEG, which could
    stop the viewer loading the scene.
    """
    try:
        with open(str(tex_path), "rb") as image_file:
            data = image_file.read()
    except Exception:
        return None
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data, "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return data, "image/jpeg"
    converted = _qt_to_png(tex_path)
    if converted is None:
        converted = _bmp_to_png(data)
    if converted is not None:
        return converted, "image/png"
    return None


def _light_rotation(direction):
    """Quaternion aiming a glTF light along direction.

    KHR_lights_punctual spot and directional lights emit
    along the node local -Z axis, so an unrotated node
    points along glTF -Z whatever the native direction
    was. direction is the native IngeTrazo direction;
    convert it to glTF axes (x, z, -y) and rotate -Z
    onto it.
    """
    target = [float(direction[0]), float(direction[2]),
              -float(direction[1])]
    length = sum(c * c for c in target) ** 0.5
    if not length:
        return None
    target = [c / length for c in target]
    # Axis = cross((0, 0, -1), target); w = 1 + dot.
    axis = [target[1], -target[0], 0.0]
    w = 1.0 - target[2]
    if w < 1e-9:
        # Target is +Z, opposite the light axis: half
        # turn about X.
        return [1.0, 0.0, 0.0, 0.0]
    norm = (sum(c * c for c in axis) + w * w) ** 0.5
    return [axis[0] / norm, axis[1] / norm,
            axis[2] / norm, w / norm]


def write_glb(buckets, path, finish="As modelled",
              viewport=None, scene=None):
    """Write the buckets as a binary glTF (.glb) file."""
    binary = bytearray()
    buffer_views = []
    accessors = []
    meshes = []
    materials = []
    images = []
    textures = []
    nodes = []

    def add_view(data, target):
        offset = len(binary)
        binary.extend(data)
        while len(binary) % 4:
            binary.append(0)
        view = {"buffer": 0, "byteOffset": offset,
                "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        return len(buffer_views) - 1

    for index, (key, verts, tris, uvs, bucket_normals) in enumerate(buckets):
        color, tex_path, alpha, face_finish = key[:4]
        finish_name = finish[0] if isinstance(
            finish, tuple) else finish
        finish_material = finish[1] if isinstance(
            finish, tuple) and len(finish) > 1 else None
        reflectivity = finish[2] if isinstance(
            finish, tuple) and len(finish) > 2 else 0.0
        if not reflectivity and face_finish:
            # The Reflective Materials plugin stamps the
            # reflectivity into the face label, e.g.
            # "metal reflectivity 0.50"; honour it so the
            # exported roughness matches the assigned
            # reflectivity instead of a fixed finish value.
            words = str(face_finish).split()
            for pos, word in enumerate(words[:-1]):
                if word == "reflectivity":
                    try:
                        reflectivity = float(words[pos + 1])
                    except ValueError:
                        pass
                    break
        if finish_material \
                and finish_material.lower() not in face_finish:
            finish_name = "As modelled"
        # glTF is Y-up; IngeTrazo is Z-up.
        positions = [(p[0], p[2], -p[1]) for p in verts]
        normals = [(n[0], n[2], -n[1])
                   for n in bucket_normals]
        pos_data = b"".join(struct.pack("<3f", *p)
                            for p in positions)
        nor_data = b"".join(struct.pack("<3f", *n)
                            for n in normals)
        idx_data = b"".join(struct.pack("<3I", *t)
                            for t in tris)
        uv_data = b"".join(struct.pack("<2f", *uv)
                           for uv in uvs)
        pos_view = add_view(pos_data, 34962)
        nor_view = add_view(nor_data, 34962)
        uv_view = add_view(uv_data, 34962)
        idx_view = add_view(idx_data, 34963)
        low = [min(p[i] for p in positions) for i in range(3)]
        high = [max(p[i] for p in positions)
                for i in range(3)]
        accessors.append({
            "bufferView": pos_view, "componentType": 5126,
            "count": len(positions), "type": "VEC3",
            "min": low, "max": high,
        })
        accessors.append({
            "bufferView": nor_view, "componentType": 5126,
            "count": len(normals), "type": "VEC3",
        })
        accessors.append({
            "bufferView": uv_view, "componentType": 5126,
            "count": len(uvs), "type": "VEC2",
        })
        accessors.append({
            "bufferView": idx_view, "componentType": 5125,
            "count": len(tris) * 3, "type": "SCALAR",
        })
        if reflectivity <= 0 and "reflectivity" in face_finish:
            try:
                reflectivity = float(
                    face_finish.rsplit("reflectivity", 1)[1]
                    .split()[0])
            except Exception:
                pass
        pbr = {
            "baseColorFactor": [color[0], color[1],
                                color[2], alpha],
            "metallicFactor": 0.9 if finish_name == "Metal"
            or "metal" in face_finish
            or "mirror" in face_finish else 0.0,
            "roughnessFactor": max(0.05, 1.0 - reflectivity)
            if reflectivity > 0 else
            0.15 if finish_name in
            ("Glossy", "Metal", "Glass") or any(
                word in face_finish for word in
                ("gloss", "metal", "glass", "vidro",
                 "mirror", "espelho")) else 0.8,
        }
        embedded = None
        if tex_path and str(tex_path).startswith("hatch:"):
            try:
                parts = str(tex_path)[6:].split(":")
                pattern = parts[0] if len(parts) > 1 else "diagonal"
                angle = float(parts[1]) if len(parts) > 1 else 0.0
                scale = float(parts[2]) if len(parts) > 2 else 1.0
                cross_hatch = len(parts) > 3 and parts[3] == "True"
                colours = parts[-1].split(";")
                rgb = [float(v) for v in colours[0].split(",")]
                ground = [float(v) for v in
                          colours[1].split(",")] \
                    if len(colours) > 1 else [1.0, 1.0, 1.0]
                rows = []
                for y in range(64):
                    row = bytearray()
                    for x in range(64):
                        step = max(4, int(16 * scale))
                        name = pattern.lower()
                        if name == "solid":
                            on = True
                        elif "hexagon" in name or "honeycomb" in name:
                            # Pointy-top hex tiling fitted to
                            # the 64px tile so it repeats with
                            # no seam: whole columns across
                            # and an even number of rows down.
                            hex_cols = max(2, int(round(
                                64.0 / (step * 0.8))))
                            width = 64.0 / hex_cols
                            hex_rows = max(2, 2 * int(round(
                                64.0 / (2 * 0.866 * width))))
                            row_h = 64.0 / hex_rows
                            half_w = width / 2.0
                            half_h = row_h / 1.5
                            hex_row = int(y / row_h)
                            best = 1e9
                            for r in (hex_row - 1, hex_row,
                                      hex_row + 1):
                                cy = r * row_h
                                offset = half_w if r % 2 else 0.0
                                col = int((x - offset) / width)
                                for c in (col - 1, col, col + 1):
                                    cx = c * width + offset
                                    q = abs(x - cx) / half_w
                                    s = abs(y - cy) / half_h
                                    dist = max(q, q / 2.0 + s)
                                    best = min(best, dist)
                            on = best > 0.84
                        elif name in ("dots", "sand", "gravel",
                                      "asphalt", "tactile",
                                      "cobblestone"):
                            on = ((x % step) - step // 2) ** 2 \
                                + ((y % step) - step // 2) ** 2 \
                                < 16
                        elif name in ("plus", "reinforced",
                                      "acoustic"):
                            on = ((x % step == step // 2
                                   and abs(y % step
                                           - step // 2) < 5)
                                  or (y % step == step // 2
                                      and abs(x % step
                                              - step // 2) < 5))
                        elif "brick" in name or "block" in name \
                                or name in ("ashlar", "tile",
                                            "parquet", "clt",
                                            "plywood", "osb",
                                            "wood_boards",
                                            "roof_tile"):
                            row_h = max(4, step // 2)
                            offset = step // 2 if (
                                y // row_h) % 2 else 0
                            on = (y % row_h < 3
                                  or (x + offset) % step < 3)
                        elif name in ("grid", "mesh",
                                      "chequer_plate",
                                      "herringbone",
                                      "wood_herringbone",
                                      "wood_cross"):
                            on = x % step < 3 or y % step < 3
                        elif "zigzag" in name or "insulation" in name \
                                or name in ("water", "grass",
                                            "shrubs", "canopy",
                                            "crops", "wetland"):
                            on = abs((x % step)
                                     - (y % step)) < 3
                        elif "wood" in name or name in (
                                "stone", "rubble", "rock",
                                "earth", "clay", "fill",
                                "rammed_earth", "concrete",
                                "lean_concrete"):
                            on = (y + int(3 * ((x % step)
                                               / step))) % step < 3
                        elif name == "dashed_diagonal":
                            on = ((x + y) % step < 3
                                  and x % (step * 2) < step)
                        elif name == "double_diagonal":
                            on = (x + y) % step < 3 \
                                or (x + y + 5) % step < 2
                        elif name == "crosshatch":
                            on = ((x + y) % step < 3
                                  or (x - y) % step < 3)
                        elif name in ("steel", "aluminium",
                                      "bronze", "lead",
                                      "glass", "plastic",
                                      "waterproofing", "plaster"):
                            on = (x + y) % step < 2
                        else:
                            on = (x + y) % step < 3
                            if cross_hatch:
                                on = on or (x - y) % step < 3
                        values = rgb if on else ground
                        row.extend(int(c * 255)
                                   for c in values)
                        row.append(255)
                    rows.append(bytes(row))
                embedded = (_png_bytes(64, 64, rows),
                            "image/png")
            except Exception:
                embedded = None
        elif tex_path and os.path.isfile(str(tex_path)):
            embedded = _embedded_image(tex_path)
        if embedded is not None:
            image_data, mime = embedded
            images.append({
                "bufferView": add_view(image_data, None),
                "mimeType": mime,
            })
            textures.append({"source": len(images) - 1})
            pbr["baseColorTexture"] = {
                "index": len(textures) - 1}
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0,
                                      alpha]
        material = {"pbrMetallicRoughness": pbr,
                    "doubleSided": True}
        if embedded is not None \
                and embedded[1] == "image/png":
            # Alpha cutout: transparent pixels are empty,
            # including for shadows.
            material["alphaMode"] = "MASK"
            material["alphaCutoff"] = 0.5
        elif alpha < 0.99:
            material["alphaMode"] = "BLEND"
        materials.append(material)
        meshes.append({"primitives": [{
            "attributes": {"POSITION": index * 4,
                           "NORMAL": index * 4 + 1,
                           "TEXCOORD_0": index * 4 + 2},
            "indices": index * 4 + 3,
            "material": index,
        }]})
        nodes.append({"mesh": index,
                      "name": "colour_%d" % index})
    cameras = []
    settings = camera_settings(viewport) if viewport else None
    if settings:
        cam = settings["camera"]
        eye = cam["lookAt"]
        target = cam["center"]
        forward = [target[i] - eye[i] for i in range(3)]
        length = sum(c * c for c in forward) ** 0.5 or 1.0
        forward = [c / length for c in forward]
        # glTF camera looks down -Z, up +Y.
        z_axis = [-c for c in forward]
        up_hint = cam["up"]
        x_axis = [up_hint[1] * z_axis[2]
                  - up_hint[2] * z_axis[1],
                  up_hint[2] * z_axis[0]
                  - up_hint[0] * z_axis[2],
                  up_hint[0] * z_axis[1]
                  - up_hint[1] * z_axis[0]]
        length = sum(c * c for c in x_axis) ** 0.5 or 1.0
        x_axis = [c / length for c in x_axis]
        y_axis = [z_axis[1] * x_axis[2]
                  - z_axis[2] * x_axis[1],
                  z_axis[2] * x_axis[0]
                  - z_axis[0] * x_axis[2],
                  z_axis[0] * x_axis[1]
                  - z_axis[1] * x_axis[0]]
        # Rotation matrix columns x/y/z to quaternion.
        m00, m01, m02 = x_axis[0], y_axis[0], z_axis[0]
        m10, m11, m12 = x_axis[1], y_axis[1], z_axis[1]
        m20, m21, m22 = x_axis[2], y_axis[2], z_axis[2]
        trace = m00 + m11 + m22
        if trace > 0:
            scale = (trace + 1.0) ** 0.5 * 2
            quat = [(m21 - m12) / scale,
                    (m02 - m20) / scale,
                    (m10 - m01) / scale, 0.25 * scale]
        elif m00 > m11 and m00 > m22:
            scale = (1.0 + m00 - m11 - m22) ** 0.5 * 2
            quat = [0.25 * scale, (m01 + m10) / scale,
                    (m02 + m20) / scale,
                    (m21 - m12) / scale]
        elif m11 > m22:
            scale = (1.0 + m11 - m00 - m22) ** 0.5 * 2
            quat = [(m01 + m10) / scale, 0.25 * scale,
                    (m12 + m21) / scale,
                    (m02 - m20) / scale]
        else:
            scale = (1.0 + m22 - m00 - m11) ** 0.5 * 2
            quat = [(m02 + m20) / scale,
                    (m12 + m21) / scale, 0.25 * scale,
                    (m10 - m01) / scale]
        import math
        fov = math.radians(cam.get("fov", 45.0))
        cameras.append({
            "type": "perspective",
            "perspective": {"yfov": fov, "znear": 0.05,
                            "zfar": 1000.0},
            "name": "IngeTrazo camera"})
        nodes.append({"camera": 0, "name": "IngeTrazo camera",
                      "translation": eye,
                      "rotation": quat})
    # Native render lights as glTF punctual lights, so
    # the viewer reads them from the file itself.
    punctual = []
    light_nodes = []
    try:
        native = ((getattr(scene, "plugin_data", None)
                   or {}).get("render_studio")
                  or {}).get("lights") or []
    except Exception:
        native = []
    for entry in native:
        # One malformed entry must not drop the lights
        # already read or leave nodes pointing at a
        # lights array that was never written.
        try:
            if not entry.get("on", True):
                continue
            kind = str(entry.get("type", "point")).lower()
            pos = entry.get("pos") or [0, 0, 3]
            light = {
                "type": "spot" if kind == "spot" else "point",
                "color": entry.get("color") or [1.0, 0.95, 0.9],
                "intensity": float(entry.get("power")
                                   or 800.0) * 100.0,
                "range": 10.0,
            }
            node = {
                "name": "IngeTrazo light %d"
                        % (len(punctual) + 1),
                "translation": [pos[0], pos[2], -pos[1]],
                "extensions": {"KHR_lights_punctual":
                               {"light": len(punctual)}}}
            if kind == "spot":
                # Native spot_angle is the full cone angle
                # in degrees and spot_blend the soft edge
                # fraction; glTF cone angles are half
                # angles in radians from the cone centre.
                import math
                angle = float(entry.get("spot_angle")
                              or 40.0)
                blend = float(entry.get("spot_blend")
                              if entry.get("spot_blend")
                              is not None else 0.25)
                outer = math.radians(
                    min(max(angle, 1.0), 179.0) / 2.0)
                inner = outer * (1.0 - min(
                    max(blend, 0.0), 1.0))
                light["spot"] = {"innerConeAngle": inner,
                                 "outerConeAngle": outer}
                rotation = _light_rotation(
                    entry.get("dir") or [0, 0, -1])
                if rotation is not None:
                    node["rotation"] = rotation
            punctual.append(light)
            light_nodes.append(node)
        except Exception:
            continue
    nodes.extend(light_nodes)
    document = {
        "asset": {"version": "2.0",
                  "generator": "IngeTrazo Filament Preview"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "images": images,
        "textures": textures,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if cameras:
        document["cameras"] = cameras
    if punctual:
        document["extensionsUsed"] = ["KHR_lights_punctual"]
        document["extensions"] = {
            "KHR_lights_punctual": {"lights": punctual}}
    json_data = json.dumps(document).encode("utf-8")
    while len(json_data) % 4:
        json_data += b" "
    total = 12 + 8 + len(json_data) + 8 + len(binary)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<III", 0x46546C67, 2, total))
        handle.write(struct.pack("<II", len(json_data),
                                 0x4E4F534A))
        handle.write(json_data)
        handle.write(struct.pack("<II", len(binary),
                                 0x004E4942))
        handle.write(bytes(binary))
    return path


def vendor_dir(system=None):
    """Per-user folder holding the Filament viewer."""
    system = system or sys.platform
    if system.startswith("win"):
        appdata = os.environ.get("APPDATA")
        if appdata:
            return os.path.join(appdata, "ingetrazo",
                                "filament_vendor")
    if system == "darwin":
        return os.path.join(
            os.path.expanduser("~"), "Library",
            "Application Support", "ingetrazo",
            "filament_vendor")
    data_home = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share")
    return os.path.join(data_home, "ingetrazo",
                        "filament_vendor")


def asset_matches(name, system=None, machine=None):
    """True when a release asset fits this system."""
    system = system or sys.platform
    machine = (machine or platform.machine()).lower()
    lowered = name.lower()
    if not lowered.endswith(".tgz"):
        return False
    if system.startswith("win"):
        return "windows" in lowered
    if system.startswith("linux"):
        return "linux" in lowered
    if system == "darwin":
        return "macos" in lowered or "darwin" in lowered \
            or "osx" in lowered
    return False


def _find_viewer_in(folder):
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower() in ("gltf_viewer",
                                "gltf_viewer.exe",
                                "sample_gltf_viewer",
                                "sample_gltf_viewer.exe"):
                return os.path.join(root, name)
    return None


def install_filament(folder=None, opener=None,
                     progress=None):
    """Download and unpack the Filament viewer.

    Returns (viewer_path, note). The release archive for
    this system is fetched from the official GitHub
    releases, unpacked into the per-user vendor folder,
    and the viewer binary located inside it. No admin
    rights, no manual environment variable.
    """
    folder = folder or vendor_dir()
    opener = opener or urllib.request.urlopen
    try:
        meta_url = ("https://api.github.com/repos/google/"
                    "filament/releases/latest")
        request = urllib.request.Request(
            meta_url, headers={"User-Agent": "IngeTrazo"})
        with opener(request) as response:
            meta = json.loads(response.read()
                              .decode("utf-8"))
        entry = None
        for item in meta.get("assets", []):
            if asset_matches(item.get("name", "")):
                entry = item
                break
        if entry is None:
            return (None,
                    "No Filament release archive for this "
                    "system in the latest release.")
        os.makedirs(folder, exist_ok=True)
        archive_path = os.path.join(folder, entry["name"])
        total = int(entry.get("size") or 0)
        done = 0
        request = urllib.request.Request(
            entry["browser_download_url"],
            headers={"User-Agent": "IngeTrazo"})
        with opener(request) as response, \
                open(archive_path, "wb") as handle:
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if progress is not None and total:
                    progress(min(100,
                                 int(done * 100 / total)))
        with tarfile.open(archive_path, "r:gz") as archive:
            root = os.path.abspath(folder)
            for member in archive.getmembers():
                target = os.path.abspath(
                    os.path.join(root, member.name))
                if target != root and not target.startswith(
                        root + os.sep):
                    return (None,
                            "Release archive contains an "
                            "unsafe path (%s); nothing was "
                            "unpacked." % member.name)
            archive.extractall(folder)
        os.remove(archive_path)
    except Exception as error:
        return (None, "Install failed: %s" % error)
    viewer = _find_viewer_in(folder)
    if viewer is None:
        return (None,
                "Filament unpacked into %s but no viewer "
                "binary was found inside." % folder)
    if not sys.platform.startswith("win"):
        try:
            os.chmod(viewer, 0o755)
        except Exception:
            pass
    return (viewer,
            "Filament installed in %s. Preview is ready."
            % folder)


def find_viewer():
    """Filament viewer binary, or None."""
    pointed = os.environ.get("FILAMENT_VIEWER")
    if pointed and os.path.exists(pointed):
        return pointed
    vendored = _find_viewer_in(vendor_dir())
    if vendored:
        return vendored
    for name in ("gltf_viewer", "filament_viewer",
                 "sample_gltf_viewer"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _viewer_window(pid):
    """Window handle of the viewer process (Windows)."""
    if not pid:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND,
                            wintypes.LPARAM)
        def callback(hwnd, _lparam):
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(
                hwnd, ctypes.byref(owner))
            if owner.value == pid and \
                    user32.IsWindowVisible(hwnd):
                found.append(hwnd)
                return False
            return True

        user32.EnumWindows(callback, 0)
        return found[0] if found else None
    except Exception:
        return None


def _vec3(value):
    try:
        return (float(value.x()), float(value.y()),
                float(value.z()))
    except Exception:
        pass
    try:
        return tuple(float(c) for c in value[:3])
    except Exception:
        return None


def camera_settings(viewport):
    """Filament settings matching the IngeTrazo camera."""
    camera = getattr(viewport, "camera", None)
    if camera is None:
        return None
    eye = camera.eye() if callable(
        getattr(camera, "eye", None)) else None
    eye = _vec3(eye)
    target = _vec3(getattr(camera, "target", None))
    up = _vec3(getattr(camera, "up_vector", None)) \
        or (0.0, 0.0, 1.0)
    if eye is None or target is None:
        return None

    def convert(point):
        # IngeTrazo Z-up to glTF Y-up, as in write_glb.
        return [point[0], point[2], -point[1]]

    settings = {"camera": {
        "enabled": True,
        "projection": "PERSPECTIVE",
        "center": convert(target),
        "lookAt": convert(eye),
        "up": convert(up),
        "near": 0.05,
        "far": 1000.0,
    }}
    fov = getattr(camera, "fov_deg", None)
    if fov:
        settings["camera"]["fov"] = float(fov)
    getter = getattr(viewport, "_sun_dir_now", None)
    if callable(getter):
        try:
            direction = getter()
            if direction and len(direction) == 3:
                sun = convert(tuple(float(v)
                                    for v in direction))
                settings["lighting"] = {
                    "sunlight": {
                        "direction": [-c for c in sun],
                        "intensity": 100000.0,
                    }}
        except Exception:
            pass
    return settings


_extra_light = [None]


def _light_type(kind):
    # The Filament viewer settings accept only POINT, SPOT,
    # FOCUSED_SPOT, DIRECTIONAL and SUN. There is no AREA
    # type, and a copied marker may carry a suffix such as
    # "FIL Light Point 1", so match on the kind word itself
    # and fall back to POINT for legacy Area markers and
    # anything unrecognised.
    text = str(kind or "").lower()
    if "focused" in text:
        return "FOCUSED_SPOT"
    if "spot" in text:
        return "SPOT"
    return "POINT"


def _settings_args(viewport, scene=None):
    settings = camera_settings(viewport)
    if not settings:
        return []
    try:
        import json
        path = os.path.join(os.path.expanduser("~"),
                            "ingetrazo_filament_settings.json")
        entries = _extra_light[0]
        if entries:
            if isinstance(entries, tuple):
                entries = [entries]
            lights = []
            for kind, gain, position in entries:
                light_type = _light_type(kind)
                light = {"type": light_type,
                         "position": position,
                         "intensity": gain,
                         # Explicit influence radius, as in
                         # the viewer settings example; a
                         # point or spot light contributes
                         # nothing beyond its falloff.
                         "falloff": 10.0,
                         "color": [1.0, 0.95, 0.9]}
                if light_type in ("SPOT", "FOCUSED_SPOT"):
                    light["direction"] = [0.0, -1.0, 0.0]
                    light["spotInner"] = 0.5
                    light["spotOuter"] = 0.7
                lights.append(light)
            settings.setdefault("lighting", {})[
                "lights"] = lights
        # Native IngeTrazo render lights live in
        # plugin_data["render_studio"]["lights"].
        try:
            native = ((getattr(scene, "plugin_data", None)
                       or {}).get("render_studio")
                      or {}).get("lights") or []
            lights = []
            for entry in native:
                if not entry.get("on", True):
                    continue
                kind = str(entry.get("type", "point")).lower()
                pos = entry.get("pos") or [0, 0, 3]
                light = {
                    "type": "SPOT" if kind == "spot"
                            else "POINT",
                    "position": [pos[0], pos[2], -pos[1]],
                    "intensity": float(
                        entry.get("power") or 800.0) * 100.0,
                    "color": entry.get("color")
                             or [1.0, 0.95, 0.9],
                    "falloff": 10.0,
                }
                if kind == "spot":
                    direction = entry.get("dir") or [0, 0, -1]
                    light["direction"] = [
                        direction[0], direction[2],
                        -direction[1]]
                    light["spotOuter"] = 0.7
                    light["spotInner"] = 0.5
                lights.append(light)
            if lights:
                settings.setdefault("lighting", {})[
                    "lights"] = lights
        except Exception:
            pass
        # Display style: sky/background, fog, AO.
        try:
            style = getattr(scene, "display_style", None)
            if style is not None:
                sky = getattr(style, "sky_color", None) \
                    if getattr(style, "sky", False) else None
                background = sky or getattr(
                    style, "background", None)
                if background:
                    settings["viewer"] = {
                        "skyboxEnabled": True,
                        "backgroundColor": list(background)}
                view = settings.setdefault("view", {})
                if getattr(style, "fog_enabled", False):
                    view["fog"] = {
                        "enabled": True,
                        "color": list(getattr(
                            style, "fog_color",
                            (0.74, 0.76, 0.78))),
                        "distance": float(getattr(
                            style, "fog_distance", 10.0)),
                        "density": float(getattr(
                            style, "fog_thickness", 10.0))
                        / 100.0}
                if getattr(style, "ambient_occlusion", False):
                    view["ssao"] = {
                        "enabled": True,
                        "radius": float(getattr(
                            style, "ao_distance", 0.5)),
                        "power": float(getattr(
                            style, "ao_intensity", 1.0))}
        except Exception:
            pass
        with open(path, "w", encoding="ascii") as handle:
            json.dump(settings, handle)
        return ["--settings", path]
    except Exception:
        return []


def preview_scene(scene, environment="Studio", finish="As modelled",
                  output_path=None, viewport=None):
    """Export glTF and open the Filament viewer."""
    buckets = collect_triangles(scene)
    if not buckets:
        return (None, "Nothing to preview: the scene is "
                      "empty.")
    output_path = output_path or os.path.join(
        os.path.expanduser("~"), "ingetrazo_preview.glb")
    try:
        write_glb(buckets, output_path, finish,
                  viewport=viewport, scene=scene)
    except Exception as error:
        return (None, "Could not write glTF scene (%s)"
                % error)
    viewer = find_viewer()
    if viewer is None:
        return (output_path,
                "Filament viewer not found: glTF scene "
                "written to %s" % output_path)
    try:
        subprocess.Popen(
            [viewer, output_path]
            + _settings_args(viewport, scene),
            cwd=os.path.dirname(viewer))
    except Exception as error:
        return (output_path,
                "Viewer failed to start (%s): glTF scene "
                "at %s" % (error, output_path))
    return (output_path,
            "Filament preview opened (%s): %s"
            % (environment, output_path))


class FilamentPreviewWidget(QWidget):
    """The Filament Preview side-tray panel."""

    def __init__(self, viewport=None, app=None):
        super().__init__()
        self._viewport = viewport
        self._app = app
        self.setWindowTitle("Filament Preview")
        layout = QVBoxLayout(self)
        # No material editor here: finishes come from
        # the Reflective Materials plugin, stamped on
        # the faces and read back in write_glb.
        self.preview_button = QPushButton("Open preview")
        self.preview_button.clicked.connect(self._preview)
        layout.addWidget(self.preview_button)
        self.export_button = QPushButton("Export GLB")
        self.export_button.clicked.connect(self._export)
        layout.addWidget(self.export_button)
        layout.addWidget(QLabel("Section colour by layer:"))
        self._layer_rows = QVBoxLayout()
        layout.addLayout(self._layer_rows)
        self.refresh_layers_button = QPushButton(
            "Update layer hatches from render")
        self.refresh_layers_button.clicked.connect(
            self._refresh_layers)
        layout.addWidget(self.refresh_layers_button)
        try:
            layout.addStretch(1)
        except Exception:
            layout.addWidget(QLabel(""))
        self.install_button = QPushButton("Install Filament")
        self.install_button.clicked.connect(self._install)
        layout.addWidget(self.install_button)
        self._install_state = None
        self._install_timer = None
        self.status_label = QLabel(
            "Real-time PBR preview of the model, for "
            "presentation while modelling.")
        layout.addWidget(self.status_label)
        try:
            self._refresh_layers()
        except Exception:
            pass

    def _refresh_layers(self):
        scene = self._scene()
        if scene is None:
            return
        while self._layer_rows.count():
            item = self._layer_rows.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for layer in list(getattr(scene, "layers", None)
                          or []):
            name = getattr(layer, "name", None)
            colour = _layer_section_colors.get(name) or \
                getattr(layer, "hatch_color", None) or \
                getattr(layer, "color", None)
            row = QHBoxLayout()
            row.addWidget(QLabel(
                "%s (%s, angle %s, scale %s)" % (
                    name,
                    getattr(layer, "hatch", None) or "solid",
                    getattr(layer, "hatch_angle", 0.0),
                    getattr(layer, "hatch_scale", 1.0))))
            self._layer_rows.addLayout(row)
        self.status_label.setText(
            "Layer hatches updated from render.")

    def _install(self):
        if self._install_state is not None:
            return
        state = {"percent": 0, "result": None}
        self._install_state = state
        self.install_button.setEnabled(False)
        self.status_label.setText(
            "Downloading Filament for this system... 0%")

        def work():
            state["result"] = install_filament(
                progress=lambda pct: state.update(
                    percent=pct))

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        if QTimer is not None:
            timer = QTimer(self)
            timer.timeout.connect(self._install_poll)
            timer.start(300)
            self._install_timer = timer
        else:
            thread.join()
            self._install_poll()

    def _install_poll(self):
        state = self._install_state
        if state is None:
            return
        if state["result"] is None:
            self.status_label.setText(
                "Downloading Filament for this system... "
                "%d%%" % state["percent"])
            return
        if self._install_timer is not None:
            self._install_timer.stop()
            self._install_timer = None
        _viewer, note = state["result"]
        self._install_state = None
        self.install_button.setEnabled(True)
        self.status_label.setText(note)


    def _viewport_now(self):
        import __main__
        return getattr(__main__, "viewport", None) \
            or getattr(self._app, "viewport", None) \
            or self._viewport

    def _scene(self):
        # Resolve the CURRENT scene at action time: the
        # pinned panel may hold a stale viewport.
        import __main__
        scene = getattr(__main__, "scene", None)
        if scene is not None:
            return scene
        viewport = getattr(__main__, "viewport", None) \
            or getattr(self._app, "viewport", None) \
            or self._viewport
        scene = getattr(viewport, "scene", None)
        if scene is not None:
            return scene
        return getattr(self._app, "scene", None)

    def _image(self):
        # Image of THIS IngeTrazo scene: export it, open
        # the Filament viewer on it, then capture.
        scene = self._scene()
        if scene is None:
            self.status_label.setText("No scene available.")
            return
        buckets = collect_triangles(scene)
        if not buckets:
            self.status_label.setText(
                "Nothing to preview: the scene is empty.")
            return
        path = os.path.join(os.path.expanduser("~"),
                            "ingetrazo_preview.png")
        try:
            from PySide6.QtWidgets import QFileDialog
            chosen, _filter = QFileDialog.getSaveFileName(
                self, "Save preview image", path,
                "PNG image (*.png)")
            if not chosen:
                self.status_label.setText(
                    "Image cancelled.")
                return
            path = chosen
            if not path.lower().endswith(".png"):
                path += ".png"
        except Exception:
            pass
        import time as _time
        glb_path = os.path.join(
            os.path.expanduser("~"),
            "ingetrazo_preview_%d.glb" % int(_time.time()))
        write_glb(buckets, glb_path,
                  viewport=self._viewport_now())
        viewer = find_viewer()
        if viewer:
            try:
                proc = subprocess.Popen(
                    [viewer, glb_path]
                    + _settings_args(self._viewport_now()),
                    cwd=os.path.dirname(viewer) or None)
                self._viewer_pid = proc.pid
            except Exception:
                pass
        self._image_path = path
        self.status_label.setText(
            "Viewer opening on this scene; frame the "
            "view, image saves in 8 seconds...")
        try:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(8000, self._capture_image)
        except Exception:
            self._capture_image()

    def _capture_image(self):
        path = getattr(self, "_image_path", None)
        if not path:
            return
        try:
            from PySide6.QtGui import QGuiApplication
            screen = QGuiApplication.primaryScreen()
            hwnd = _viewer_window(
                getattr(self, "_viewer_pid", None))
            if not hwnd:
                self.status_label.setText(
                    "Filament window not found; image "
                    "not captured.")
                return
            pixmap = screen.grabWindow(hwnd)
            # Crop away the viewer's control sidebar
            # (left ~320 px) so only the image remains.
            if hwnd and pixmap.width() > 640:
                sidebar = int(320 * pixmap.devicePixelRatio()
                              ) if hasattr(
                    pixmap, "devicePixelRatio") else 320
                pixmap = pixmap.copy(
                    sidebar, 0,
                    pixmap.width() - sidebar,
                    pixmap.height())
            if pixmap.save(path):
                self.status_label.setText(
                    "Preview image saved: %s" % path)
                return
            raise RuntimeError("save failed")
        except Exception as exc:
            self.status_label.setText(
                "Could not capture image: %s" % exc)

    def _export(self):
        scene = self._scene()
        if scene is None:
            self.status_label.setText("No scene available.")
            return
        buckets = collect_triangles(scene)
        if not buckets:
            self.status_label.setText(
                "Nothing to export: the scene is empty.")
            return
        path = os.path.join(os.path.expanduser("~"),
                            "ingetrazo_export.glb")
        try:
            from PySide6.QtWidgets import QFileDialog
            chosen, _filter = QFileDialog.getSaveFileName(
                self, "Export GLB", path,
                "glTF binary (*.glb)")
            if not chosen:
                self.status_label.setText(
                    "Export cancelled.")
                return
            path = chosen
            if not path.lower().endswith(".glb"):
                path += ".glb"
        except Exception:
            pass
        # Same lights as the preview: an exported GLB
        # without them would silently lose the native
        # render lights the preview shows.
        write_glb(buckets, path, scene=scene)
        self.status_label.setText(
            "GLB exported: %s" % path)

    def _preview(self):
        self._refresh_layers()
        started = time.time()
        scene = self._scene()
        if scene is None:
            self.status_label.setText("No scene available.")
            return
        _path, note = preview_scene(
            scene,
            environment="Studio",
            viewport=self._viewport_now())
        self.status_label.setText(
            "%s (%.2fs)" % (note, time.time() - started))


class FilamentPreviewTool(Tool):
    """Tool entry point: opens the Filament Preview panel."""

    name = "Filament Preview"

    def activate(self, viewport=None, app=None):
        widget = FilamentPreviewWidget(viewport=viewport,
                                       app=app)
        if ExtensionApp is not None and viewport is not None:
            try:
                window = viewport.window()
                ext = ExtensionApp(window, "filament_preview")
                ext.add_panel("Filament Preview", widget,
                              name="filament_preview")
                return widget
            except Exception:
                pass
        widget.show()
        return widget


def setup(app):
    """Pin the panel in the plugins window from startup."""
    try:
        widget = FilamentPreviewWidget(
            viewport=getattr(app, "viewport", None), app=app)
        app.add_panel("Filament Preview", widget,
                      name="filament_preview")
    except Exception:
        pass
