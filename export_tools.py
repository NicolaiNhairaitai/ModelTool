"""Export: Collision (UBX/UCX), Export FBX, Export Building (JSON)."""

import bpy
import bmesh
import re
import json
import os
import math
import numpy as np
from mathutils import Matrix
from .common import is_collection_instance, safe_world_quat, atlat_mask_name
from .ui_base import _sub_panel

def _export_transform(obj):
    """(location, euler XYZ, scale) để export. GIỮ NGUYÊN dấu scale và góc mà người dùng đặt:
    scale (1,1,-1) + rotate (0,0,0) vẫn ra (1,1,-1) + (0,0,0), không bị decompose thành scale dương + xoay 180°."""
    if obj.parent is None and obj.rotation_mode == 'XYZ':
        return obj.location.copy(), obj.rotation_euler.copy(), obj.scale.copy()
    # Có Parent hoặc Rotation Mode khác: dùng ma trận, nhưng vẫn lấy dấu scale từ giá trị người dùng đặt
    from mathutils import Vector
    m = obj.matrix_world if obj.parent is not None else obj.matrix_basis
    m3 = m.to_3x3()
    scl = []
    cols = []
    for i in range(3):
        c = m3.col[i].copy()
        ln = c.length
        sg = -1.0 if obj.scale[i] < 0 else 1.0
        scl.append(sg * ln)
        cols.append(c / (sg * ln) if ln > 1e-12 else c)
    rot_m = Matrix((cols[0], cols[1], cols[2])).transposed()
    if rot_m.determinant() < 0:                    # parent bị mirror: không tách dấu được, dùng decompose chuẩn
        loc, rot_q, sc = m.decompose()
        return loc, rot_q.to_euler('XYZ', obj.rotation_euler), sc
    return m.to_translation(), rot_m.to_euler('XYZ', obj.rotation_euler), Vector(scl)



# ---------------------------------------------------------------------------
# UE COLLISION (UBX / UCX)
# ---------------------------------------------------------------------------
uecol_COLLISION_PREFIXES = ("UBX_", "UCX_", "USP_", "UCP_")

uecol_SUPPORTED_TYPES = {"MESH", "CURVE", "SURFACE", "FONT"}

uecol_COLLECTION_NAME = "Collision"

# ----------------------------------------------------------------------------
# Thu thập hình học (world space)
# ----------------------------------------------------------------------------
def uecol_is_collision_name(name):
    return name.startswith(uecol_COLLISION_PREFIXES)

def uecol_gather_world_geometry(objs, depsgraph):
    """Trả về (P, T): P = (n,3) đỉnh world, T = (m,3) chỉ số tam giác."""
    pts_list, tri_list, offset = [], [], 0
    for ob in objs:
        eo = ob.evaluated_get(depsgraph)  # đã gồm modifier
        try:
            me = eo.to_mesh()
        except RuntimeError:
            continue
        if me is None:
            continue
        try:
            n = len(me.vertices)
            if n == 0:
                continue
            co = np.empty(n * 3, dtype=np.float32)
            me.vertices.foreach_get("co", co)
            me.calc_loop_triangles()
            nt = len(me.loop_triangles)
            tri = np.empty(nt * 3, dtype=np.int32)
            if nt:
                me.loop_triangles.foreach_get("vertices", tri)
        finally:
            eo.to_mesh_clear()

        co = co.reshape(-1, 3).astype(np.float64)
        M = np.array(ob.matrix_world, dtype=np.float64)
        pts_list.append(co @ M[:3, :3].T + M[:3, 3])
        tri_list.append(tri.reshape(-1, 3).astype(np.int64) + offset)
        offset += n

    if not pts_list:
        return None
    return np.concatenate(pts_list), np.concatenate(tri_list)

# ----------------------------------------------------------------------------
# Convex hull bằng bmesh
# ----------------------------------------------------------------------------
def uecol_hull_bm(points):
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p)
    bmesh.ops.convex_hull(bm, input=bm.verts[:])
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    return bm

def uecol_dissolve(bm, angle_deg):
    bmesh.ops.dissolve_limit(
        bm,
        angle_limit=math.radians(angle_deg),
        verts=bm.verts[:],
        edges=bm.edges[:],
    )

def uecol_build_hull_bm(points, max_verts=32, offset=0.0):
    """Tạo bmesh convex hull từ tập điểm, giới hạn số đỉnh, có offset theo normal."""
    pts = np.asarray(points, dtype=np.float64).tolist()
    bm = uecol_hull_bm([tuple(p) for p in pts])
    uecol_dissolve(bm, 0.5)

    if len(bm.verts) > max_verts:
        # Tăng dần góc dissolve để bỏ bớt đỉnh gần phẳng, rồi hull lại cho chắc chắn lồi
        for deg in (1, 2.5, 5, 8, 12, 18, 25, 35, 45, 60, 75):
            uecol_dissolve(bm, deg)
            if len(bm.verts) <= max_verts:
                break
        remain = [tuple(v.co) for v in bm.verts]
        bm.free()
        bm = uecol_hull_bm(remain)
        uecol_dissolve(bm, 0.5)

    if offset:
        bm.normal_update()
        for v in bm.verts:
            v.co += v.normal * offset
    return bm

def uecol_hull_volume(pts):
    """Thể tích convex hull (dùng cho thuật toán decomposition)."""
    if len(pts) < 4:
        return 0.0
    bm = bmesh.new()
    try:
        for p in pts.astype(np.float64).tolist():
            bm.verts.new(p)
        bmesh.ops.convex_hull(bm, input=bm.verts[:])
        return abs(bm.calc_volume())
    except Exception:
        return 0.0
    finally:
        bm.free()

# ----------------------------------------------------------------------------
# UBX: Box
# ----------------------------------------------------------------------------
def uecol_pca_basis(P, T):
    """Trục chính (PCA), có trọng số theo diện tích tam giác nếu có."""
    if len(T):
        tri = P[T]
        pts = tri.mean(axis=1)
        w = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        if w.sum() <= 1e-12:
            w = np.ones(len(pts))
    else:
        pts, w = P, np.ones(len(P))
    mean = (pts * w[:, None]).sum(axis=0) / w.sum()
    c = pts - mean
    cov = (c * w[:, None]).T @ c / w.sum()
    _, vecs = np.linalg.eigh(cov)
    vecs = vecs[:, ::-1].copy()
    if np.linalg.det(vecs) < 0:
        vecs[:, 2] *= -1
    return vecs

def uecol_box_extent(P, basis):
    L = P @ basis
    mn, mx = L.min(axis=0), L.max(axis=0)
    return mn, mx, float(np.prod(np.maximum(mx - mn, 1e-9)))

def uecol_hull_points_and_faces(P, max_faces=32):
    """Đỉnh convex hull + các pháp tuyến mặt hull lớn nhất (đã gộp mặt phẳng)."""
    bm = uecol_hull_bm([tuple(p) for p in P.tolist()])
    uecol_dissolve(bm, 0.5)
    bm.normal_update()
    hp = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
    faces = sorted(bm.faces, key=lambda f: -f.calc_area())[:max_faces]
    normals = [np.array(tuple(f.normal), dtype=np.float64) for f in faces]
    bm.free()
    return hp, normals

def uecol_face_aligned_basis(hp, normals):
    """OBB thể tích nhỏ nhất: một mặt hộp trùng một mặt hull, xoay trong mặt đó để diện tích nhỏ nhất.
    Với tấm phẳng/hộp xoay xiên trong 3D, cách này cho kết quả sát gần như tuyệt đối."""
    def area_at(q, ang):
        c, s_ = math.cos(ang), math.sin(ang)
        x = q[:, 0] * c + q[:, 1] * s_
        y = -q[:, 0] * s_ + q[:, 1] * c
        return (x.max() - x.min()) * (y.max() - y.min()), c, s_

    best, best_vol = None, float("inf")
    for n in normals:
        n = n / (np.linalg.norm(n) + 1e-12)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        q = np.stack([hp @ u, hp @ v], axis=1)
        h = float((hp @ n).max() - (hp @ n).min())
        coarse = min(np.radians(np.arange(0.0, 90.0, 1.0)), key=lambda a_: area_at(q, a_)[0])
        fine = min(coarse + np.radians(np.arange(-1.0, 1.0001, 0.05)), key=lambda a_: area_at(q, a_)[0])
        area, c, s_ = area_at(q, fine)
        vol = area * max(h, 1e-9)
        if vol < best_vol:
            ax_u = u * c + v * s_
            ax_v = -u * s_ + v * c
            B = np.stack([ax_u, ax_v, n], axis=1)
            if np.linalg.det(B) < 0:
                B[:, 2] *= -1
            best, best_vol = B, vol
    return best

def uecol_build_box_bm(P, T, owner, mode, offset):
    ident = np.eye(3)
    active = np.array(safe_world_quat(owner).to_matrix(), dtype=np.float64)
    P_eval = P
    if mode == "AABB":
        cands = [(ident, 1.0)]
    elif mode == "ACTIVE":
        cands = [(active, 1.0)]
    elif mode == "PCA":
        cands = [(uecol_pca_basis(P, T), 1.0)]
    else:  # BEST: ưu tiên hộp thẳng hàng nếu gần bằng, còn lại lấy hộp nhỏ nhất
        hp, normals = uecol_hull_points_and_faces(P)
        cands = [(ident, 1.0), (active, 1.0), (uecol_pca_basis(P, T), 1.02)]
        if normals:
            cands.append((uecol_face_aligned_basis(hp, normals), 1.02))
        P_eval = hp

    best = min(cands, key=lambda c: uecol_box_extent(P_eval, c[0])[2] * c[1])[0]
    mn, mx, _ = uecol_box_extent(P, best)
    mn = mn - offset
    mx = mx + offset
    flat = (mx - mn) < 1e-4  # tránh hộp bị dẹt hoàn toàn
    mn[flat] -= 5e-4
    mx[flat] += 5e-4

    corners = np.array(
        [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])]
    )
    world = corners @ best.T
    return uecol_build_hull_bm(world, max_verts=8, offset=0.0)

# ----------------------------------------------------------------------------
uecol_OFF = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.int64)

uecol_SH = 21

uecol_MASK = (1 << uecol_SH) - 1

def uecol_corner_points(vox):
    """Góc của các voxel, đã loại bớt điểm không thể là đỉnh của hull."""
    c = (vox[:, None, :] + uecol_OFF[None, :, :]).reshape(-1, 3)
    key = np.unique((c[:, 1] << (2 * uecol_SH)) | (c[:, 2] << uecol_SH) | c[:, 0])
    col = key >> uecol_SH  # cột (y,z)
    first = np.empty(len(key), dtype=bool)
    last = np.empty(len(key), dtype=bool)
    first[0] = True
    first[1:] = col[1:] != col[:-1]
    last[-1] = True
    last[:-1] = col[:-1] != col[1:]
    key = key[first | last]  # chỉ giữ min/max x trong mỗi cột
    return np.stack([key & uecol_MASK, (key >> uecol_SH) & uecol_MASK, key >> (2 * uecol_SH)], axis=1)

def uecol_excess(vox):
    hv = uecol_hull_volume(uecol_corner_points(vox).astype(np.float64))
    return hv - len(vox), hv

def uecol_subdivide_triangles(tris, max_edge, max_rounds=14, max_count=3_000_000):
    for _ in range(max_rounds):
        if len(tris) == 0:
            break
        e0 = np.linalg.norm(tris[:, 1] - tris[:, 0], axis=1)
        e1 = np.linalg.norm(tris[:, 2] - tris[:, 1], axis=1)
        e2 = np.linalg.norm(tris[:, 0] - tris[:, 2], axis=1)
        big = np.maximum(np.maximum(e0, e1), e2) > max_edge
        if not big.any() or len(tris) > max_count:
            break
        keep, t = tris[~big], tris[big]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tris = np.concatenate(
            [
                keep,
                np.stack([a, ab, ca], axis=1),
                np.stack([ab, b, bc], axis=1),
                np.stack([ca, bc, c], axis=1),
                np.stack([ab, bc, ca], axis=1),
            ]
        )
    return tris

def uecol_fill_voxels(idx, dims):
    """Voxel bề mặt -> voxel đặc (flood fill từ bên ngoài)."""
    shape = tuple(int(d) + 2 for d in dims)
    g = np.zeros(shape, dtype=bool)
    g[idx[:, 0] + 1, idx[:, 1] + 1, idx[:, 2] + 1] = True
    out = np.zeros_like(g)
    out[0] = out[-1] = True
    out[:, 0] = out[:, -1] = True
    out[:, :, 0] = out[:, :, -1] = True
    free = ~g
    cnt = int(out.sum())
    for _ in range(4096):
        n = out.copy()
        n[1:] |= out[:-1]
        n[:-1] |= out[1:]
        n[:, 1:] |= out[:, :-1]
        n[:, :-1] |= out[:, 1:]
        n[:, :, 1:] |= out[:, :, :-1]
        n[:, :, :-1] |= out[:, :, 1:]
        n &= free
        c = int(n.sum())
        out = n
        if c == cnt:
            break
        cnt = c
    return (np.argwhere(~out) - 1).astype(np.int64)

def uecol_best_split(vox, ncand=8, min_frac=0.02):
    """Tìm mặt phẳng cắt (song song trục) làm tổng thể tích 'thừa' của 2 hull nhỏ nhất."""
    N = len(vox)
    min_sz = max(1, int(N * min_frac))
    best, best_score = None, float("inf")
    for ax in range(3):
        vals = np.unique(vox[:, ax])
        if len(vals) < 2:
            continue
        cands = vals[1:]
        if len(cands) > ncand:
            cands = cands[np.linspace(0, len(cands) - 1, ncand).round().astype(int)]
        for c in cands:
            m = vox[:, ax] < c
            na = int(m.sum())
            if na < min_sz or N - na < min_sz:
                continue
            A, B = vox[m], vox[~m]
            score = uecol_excess(A)[0] + uecol_excess(B)[0]
            if score < best_score:
                best_score, best = score, (A, B)
    return best

def uecol_split_voxels(vox, max_hulls, threshold):
    def make(v):
        ex, hv = uecol_excess(v)
        conc = max(0.0, ex / hv) if hv > 0 else 0.0
        return [v, conc]

    nodes, done = [make(vox)], []
    while len(nodes) + len(done) < max_hulls and nodes:
        i = max(range(len(nodes)), key=lambda k: nodes[k][1])
        if nodes[i][1] < threshold:
            break
        node = nodes.pop(i)
        res = uecol_best_split(node[0])
        if res is None:
            done.append(node)
            continue
        nodes += [make(res[0]), make(res[1])]
    return [n[0] for n in nodes + done]

def uecol_decompose_points(P, T, basis, resolution, max_hulls, threshold):
    """Trả về list các mảng điểm (world) - mỗi mảng là 1 hull."""
    L = P @ basis
    mn = L.min(axis=0)
    ext = np.maximum(L.max(axis=0) - mn, 1e-6)
    vs = float(ext.max()) / resolution
    dims = np.floor(ext / vs).astype(np.int64) + 1

    parts = [L]
    if len(T):
        tris = uecol_subdivide_triangles(L[T], vs * 0.5)
        parts += [tris.reshape(-1, 3), tris.mean(axis=1)]
    S = np.concatenate(parts)

    # bỏ điểm trùng
    q = np.round(S / (vs * 0.05)).astype(np.int64)
    q -= q.min(axis=0)
    m = q.max(axis=0) + 1
    key = (q[:, 0] * m[1] + q[:, 1]) * m[2] + q[:, 2]
    _, ui = np.unique(key, return_index=True)
    S = S[ui]

    idx = np.minimum(np.floor((S - mn) / vs).astype(np.int64), dims - 1)
    vox = uecol_fill_voxels(idx, dims)
    clusters = uecol_split_voxels(vox, max_hulls, threshold)

    label = np.full(tuple(int(d) for d in dims), -1, dtype=np.int32)
    for k, c in enumerate(clusters):
        label[c[:, 0], c[:, 1], c[:, 2]] = k
    lab = label[idx[:, 0], idx[:, 1], idx[:, 2]]

    result = []
    for k, c in enumerate(clusters):
        pts = S[lab == k]  # điểm bề mặt thật -> hull bám sát mesh
        if len(pts) < 4:
            pts = mn + uecol_corner_points(c).astype(np.float64) * vs
        result.append(pts @ basis.T)
    return result

# ----------------------------------------------------------------------------
# Tạo object
# ----------------------------------------------------------------------------
def uecol_get_collision_collection(context):
    scene = context.scene
    coll = bpy.data.collections.get(uecol_COLLECTION_NAME)
    if coll is None:
        coll = bpy.data.collections.new(uecol_COLLECTION_NAME)
    linked = {c.name for c in scene.collection.children_recursive}
    if coll.name not in linked:
        scene.collection.children.link(coll)
    return coll

def uecol_remove_old_collisions(prefix, base):
    pat = re.compile(rf"^{prefix}_{re.escape(base)}_\d+(\.\d+)?$")
    for ob in list(bpy.data.objects):
        if pat.match(ob.name):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me is not None and me.users == 0:
                bpy.data.meshes.remove(me)

def uecol_unique_name(prefix, base, start=0):
    i = start
    while True:
        name = f"{prefix}_{base}_{i:02d}"
        if name not in bpy.data.objects:
            return name, i + 1
        i += 1

def uecol_bm_to_object(bm, name, owner, collections, parent_to_owner, triangulate=True):
    # world -> local của owner, để pivot/transform trùng owner (UE cần vậy)
    bm.transform(owner.matrix_world.inverted_safe())
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if triangulate:
        bmesh.ops.triangulate(
            bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY"
        )
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.matrix_world = owner.matrix_world.copy()
    ob.display_type = "WIRE"
    ob.hide_render = True
    for c in collections:
        c.objects.link(ob)
    if parent_to_owner:
        ob.parent = owner
        ob.matrix_parent_inverse = owner.matrix_world.inverted_safe()
    return ob

def uecol_find_collisions_for_root(scene, root_name):
    """Tất cả UBX_/UCX_/USP_/UCP_<root_name>_NN trong scene (kể cả ở collection 'Collision')."""
    pat = re.compile(rf"^(UBX|UCX|USP|UCP)_{re.escape(root_name)}_\d+(\.\d+)?$")
    return [o for o in scene.objects if o.type == "MESH" and pat.match(o.name)]

def atlat_uecol_apply_visibility(scene):
    """Ẩn/hiện TOÀN BỘ collision (UBX_/UCX_/USP_/UCP_) của cả scene, không phân biệt loại.
    Dùng hide_viewport (icon màn hình) nên có tác dụng cho mọi view layer, kể cả collection bị exclude
    hoặc collection nguồn của Collection Instance."""
    s = getattr(scene, "atlat_ue_col", None)
    if s is None: return
    show = s.show_collision
    for o in bpy.data.objects:  # toàn bộ file (kể cả collection nguồn của instance không nằm trong scene)
        if o.library is not None or not uecol_is_collision_name(o.name): continue
        try:
            if show:
                if o.hide_viewport: o.hide_viewport = False
                if o.hide_get(): o.hide_set(False)
            elif not o.hide_viewport:
                o.hide_viewport = True
        except Exception: pass

def _atlat_uecol_show_update(self, context):
    atlat_uecol_apply_visibility(self.id_data)

_atlat_uecol_state = {"n": -1}

@bpy.app.handlers.persistent
def atlat_uecol_depsgraph_handler(scene, depsgraph=None):
    """Đang tắt hiện collision mà có object mới (import FBX, Update Source, copy...) -> ẩn luôn UBX/UCX mới."""
    n = len(bpy.data.objects)
    if n == _atlat_uecol_state["n"]: return
    _atlat_uecol_state["n"] = n
    s = getattr(scene, "atlat_ue_col", None)
    if s is not None and not s.show_collision:
        atlat_uecol_apply_visibility(scene)

def uecol_world_matrix(o):
    """Matrix world tính từ matrix_basis + parent (không phụ thuộc depsgraph, vì object ẩn có thể không được cập nhật)."""
    if o.parent is not None and o.parent_type == 'OBJECT':
        return o.parent.matrix_world @ o.matrix_parent_inverse @ o.matrix_basis
    if o.parent is None:
        return o.matrix_basis.copy()
    return o.matrix_world.copy()

class ATLAT_UECollisionSettings(bpy.types.PropertyGroup):
    ui_expand: bpy.props.BoolProperty(name="Mở cài đặt", default=False)
    show_collision: bpy.props.BoolProperty(
        name="Hiện Collision",
        description="Bật: hiện collision. Tắt: ẩn TOÀN BỘ UBX_/UCX_/USP_/UCP_ trong cả scene (kể cả cái mới import). Export FBX vẫn xuất bình thường",
        default=True, update=_atlat_uecol_show_update)
    export_with_collision: bpy.props.BoolProperty(
        name="Export kèm Collision",
        description="Export FBX sẽ chừa UBX_/UCX_ ra khỏi mesh gộp, rồi xuất chúng chung file với mesh (tên khớp để Unreal nhận)",
        default=True,
    )
    combine: bpy.props.BoolProperty(
        name="Gộp tất cả object chọn",
        description="Bật: 1 collision bao phủ mọi object chọn, đặt tên theo object active. Tắt: mỗi object có collision riêng",
        default=True,
    )
    replace_existing: bpy.props.BoolProperty(
        name="Thay collision cũ cùng tên",
        description="Xóa UBX_/UCX_ cũ của cùng object trước khi tạo, tránh hậu tố .001",
        default=True,
    )
    use_collection: bpy.props.BoolProperty(
        name="Đưa vào collection 'Collision'",
        description="Tắt: collision nằm cùng collection với object gốc (Export FBX vẫn tự chừa chúng ra khỏi mesh gộp)",
        default=True,
    )
    parent_to_owner: bpy.props.BoolProperty(name="Parent vào object active", default=False)
    triangulate: bpy.props.BoolProperty(
        name="Triangulate", description="Chuyển toàn bộ mặt (n-gon/quad) thành tam giác", default=True)
    offset: bpy.props.FloatProperty(
        name="Offset", description="Nới (+) hoặc co (-) collision",
        subtype="DISTANCE", unit="LENGTH", default=0.0, soft_min=-1.0, soft_max=1.0)
    box_mode: bpy.props.EnumProperty(
        name="Kiểu box",
        items=[
            ("BEST", "Best fit", "Thử nhiều hướng, lấy hộp thể tích nhỏ nhất"),
            ("AABB", "AABB (trục world)", "Hộp thẳng theo trục world"),
            ("ACTIVE", "Theo trục object", "Hộp xoay theo object active"),
            ("PCA", "PCA", "Hộp theo trục chính của hình dạng"),
        ],
        default="BEST")
    hull_mode: bpy.props.EnumProperty(
        name="Kiểu convex",
        items=[
            ("SINGLE", "1 Hull", "Một convex hull duy nhất"),
            ("DECOMP", "Nhiều Hull", "Chia nhỏ vật thể lõm thành nhiều hull"),
        ],
        default="SINGLE")
    max_verts: bpy.props.IntProperty(
        name="Max đỉnh / hull", default=32, min=8, max=255,
        description="Giới hạn số đỉnh mỗi hull (UE giới hạn ~255)")
    max_hulls: bpy.props.IntProperty(name="Max số hull", default=8, min=2, max=32)
    concavity: bpy.props.FloatProperty(
        name="Ngưỡng độ lõm", default=0.10, min=0.005, max=0.5, subtype="FACTOR",
        description="Hull nào còn 'lõm' hơn mức này sẽ bị chia tiếp. Nhỏ = bám sát hơn, nhiều hull hơn")
    resolution: bpy.props.IntProperty(
        name="Độ phân giải voxel", default=32, min=12, max=64,
        description="Số voxel theo cạnh dài nhất. Cao = chính xác nhưng chậm hơn")
    align_to_active: bpy.props.BoolProperty(
        name="Cắt theo trục object active", default=True,
        description="Các mặt phẳng cắt hull song song với trục local của object active")

class OBJECT_OT_atlat_make_ue_collision(bpy.types.Operator):
    bl_idname = "object.atlat_make_ue_collision"
    bl_label = "Create UE Collision"
    bl_description = "Tạo collision UBX (box) hoặc UCX (convex) cho các object đang chọn"
    bl_options = {"REGISTER", "UNDO"}

    shape: bpy.props.EnumProperty(
        name="Shape",
        items=[("BOX", "UBX (Box)", ""), ("CONVEX", "UCX (Convex)", "")],
        default="CONVEX")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(context.selected_objects)

    def execute(self, context):
        s = context.scene.atlat_ue_col
        sel = [o for o in context.selected_objects
               if o.type in uecol_SUPPORTED_TYPES and not uecol_is_collision_name(o.name)]
        if not sel:
            self.report({"ERROR"}, "Cần chọn ít nhất 1 object mesh (không phải UBX_/UCX_)")
            return {"CANCELLED"}

        active = context.view_layer.objects.active
        owner = active if active in sel else sel[0]
        groups = [(owner, sel)] if s.combine else [(o, [o]) for o in sel]
        prefix = "UBX" if self.shape == "BOX" else "UCX"

        dg = context.evaluated_depsgraph_get()
        jobs = []
        for own, objs in groups:
            geo = uecol_gather_world_geometry(objs, dg)
            if geo is not None:
                jobs.append((own, geo))
        if not jobs:
            self.report({"ERROR"}, "Không có đỉnh nào để tạo collision")
            return {"CANCELLED"}

        win = context.window
        if win: win.cursor_set("WAIT")
        try:
            total = 0
            for own, (P, T) in jobs:
                if s.replace_existing:
                    uecol_remove_old_collisions(prefix, own.name)
                if s.use_collection:
                    colls = [uecol_get_collision_collection(context)]
                else:
                    colls = list(own.users_collection) or [context.collection]

                if self.shape == "BOX":
                    bms = [uecol_build_box_bm(P, T, own, s.box_mode, s.offset)]
                elif s.hull_mode == "SINGLE":
                    bms = [uecol_build_hull_bm(P, s.max_verts, s.offset)]
                else:
                    basis = (np.array(safe_world_quat(own).to_matrix(), dtype=np.float64)
                             if s.align_to_active else np.eye(3))
                    pts_groups = uecol_decompose_points(P, T, basis, s.resolution, s.max_hulls, s.concavity)
                    bms = [uecol_build_hull_bm(g, s.max_verts, s.offset) for g in pts_groups]

                nxt = 0
                for bm in bms:
                    name, nxt = uecol_unique_name(prefix, own.name, nxt)
                    uecol_bm_to_object(bm, name, own, colls, s.parent_to_owner, s.triangulate)
                    total += 1
        finally:
            if win: win.cursor_set("DEFAULT")

        if not s.show_collision: s.show_collision = True  # đang ẩn mà tạo mới thì hiện lại
        self.report({"INFO"}, f"Đã tạo {total} collision {prefix}")
        return {"FINISHED"}

def atlat_draw_ue_collision(layout, scene):
    s = scene.atlat_ue_col
    box = layout.box()
    row = box.row()
    row.prop(s, "ui_expand", text="Collision (UBX / UCX)", emboss=False,
             icon='TRIA_DOWN' if s.ui_expand else 'TRIA_RIGHT')
    row = box.row(align=True); row.scale_y = 1.3
    op = row.operator("object.atlat_make_ue_collision", text="UBX Box", icon='MESH_CUBE'); op.shape = 'BOX'
    op = row.operator("object.atlat_make_ue_collision", text="UCX Convex", icon='MESH_ICOSPHERE'); op.shape = 'CONVEX'
    row.prop(s, "show_collision", text="", toggle=True, icon='HIDE_OFF' if s.show_collision else 'HIDE_ON')
    if not s.ui_expand: return
    col = box.column(align=True)
    col.prop(s, "combine"); col.prop(s, "replace_existing"); col.prop(s, "use_collection")
    col.prop(s, "parent_to_owner"); col.prop(s, "triangulate"); col.prop(s, "offset")
    sub = box.box(); sub.label(text="UBX", icon='MESH_CUBE'); sub.prop(s, "box_mode", text="")
    sub = box.box(); sub.label(text="UCX", icon='MESH_ICOSPHERE')
    sub.prop(s, "hull_mode", text=""); sub.prop(s, "max_verts")
    if s.hull_mode == "DECOMP":
        sub.prop(s, "max_hulls"); sub.prop(s, "concavity", slider=True)
        sub.prop(s, "resolution"); sub.prop(s, "align_to_active")

# ---------------------------------------------------------------------------
# UNREAL EXPORT
# ---------------------------------------------------------------------------
class NTT_OT_unreal_export_building(bpy.types.Operator):
    bl_idname = "ntt.unreal_export_building"
    bl_label = "Export Building (JSON)"
    bl_options = {'REGISTER'}
    @classmethod
    def poll(cls, context): return any(is_collection_instance(o) for o in context.selected_objects)
    def execute(self, context):
        scene = context.scene
        raw_path = getattr(scene, "atlat_unreal_json_path", " ")
        if not raw_path:
            self.report({'ERROR'}, "Chưa nhập đường dẫn file JSON")
            return {'CANCELLED'}
        filepath = bpy.path.abspath(raw_path)
        def normalize_deg(deg):
            deg = deg % 360.0
            if deg > 180.0: deg -= 360.0
            return deg
        data = {}; count = 0
        for obj in context.selected_objects:
            if not is_collection_instance(obj): continue
            loc, rot, scl = _export_transform(obj)
            # Script phía Unreal đọc rotation theo kiểu Rotator(roll=-x, pitch=-y, yaw=-z).
            # Quy đổi đúng Blender -> Unreal là roll=+x, pitch=-y, yaw=-z, nên chỉ cần đảo dấu riêng trục X ở đây
            # (Y và Z đã đúng sẵn). Làm vậy thì xoay đồng thời X/Y/Z đều khớp.
            def _deg(v): return round(normalize_deg(math.degrees(v)), 4) + 0.0
            data[obj.name] = {
                "location": [[loc.x * 100.0, loc.y * 100.0, loc.z * 100.0]],
                "rotation": [[_deg(-rot.x), _deg(rot.y), _deg(rot.z)]],
                "scale": [[scl.x, scl.y, scl.z]],
            }
            count += 1
        if count == 0:
            self.report({'WARNING'}, "Không có Collection Instance nào trong vùng chọn")
            return {'CANCELLED'}
        try:
            out_dir = os.path.dirname(filepath)
            if out_dir and not os.path.isdir(out_dir): os.makedirs(out_dir, exist_ok=True)
            with open(filepath, 'w', encoding='utf-8') as f: json.dump(data, f, indent=4)
        except Exception as e:
            self.report({'ERROR'}, f"Không ghi được file: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Đã export {count} Collection Instance vào {filepath}")
        return {'FINISHED'}

_FBX_CONVERTIBLE = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
FBX_REPORT_TEXT = "UE_FBX_Report"

def _root_collection(root_obj):
    """Collection cùng tên với root object (quy ước của tool Export FBX)."""
    for c in root_obj.users_collection:
        if c.name == root_obj.name:
            return c
    return None

def _fbx_preflight(scene, root_objs):
    """Kiểm tra TRƯỚC khi export: mọi object sẽ bị join vào mỗi module đều phải có kênh mask (Matslots)
    đúng tên, đúng loại (BYTE_COLOR) và domain (CORNER). Lý do: join ghép kênh màu theo tên, object nào thiếu
    sẽ bị điền giá trị mặc định -> sai slot trong Unreal mà không có cảnh báo.
    Trả về (tên mask, [(tên collection, [thông báo...]), ...])."""
    mask = atlat_mask_name(scene)
    errors = []
    seen = set()
    for root_obj in root_objs:
        coll = _root_collection(root_obj)
        if coll is None or coll.name in seen:
            continue
        seen.add(coll.name)
        msgs = []
        for o in coll.objects:
            if uecol_is_collision_name(o.name) or o.type not in _FBX_CONVERTIBLE:
                continue
            if o.type != 'MESH':
                msgs.append("'%s' (%s): không phải mesh nên không có '%s' - hãy Convert to Mesh rồi gán Matslots" % (o.name, o.type, mask))
                continue
            ca = o.data.color_attributes
            a = ca.get(mask)
            if a is None:
                alt = next((x.name for x in ca if x.name.lower() == mask.lower()), None)
                if alt:
                    msgs.append("'%s': kênh tên '%s' khác hoa/thường so với '%s' - hãy đổi tên cho khớp" % (o.name, alt, mask))
                else:
                    msgs.append("'%s': thiếu kênh '%s'" % (o.name, mask))
            elif a.data_type != 'BYTE_COLOR' or a.domain != 'CORNER':
                msgs.append("'%s': kênh '%s' sai kiểu (%s/%s), cần BYTE_COLOR/CORNER" % (o.name, mask, a.data_type, a.domain))
        if msgs:
            errors.append((coll.name, msgs))
    return mask, errors

def _keep_only_mask(me, mask):
    """Xoá mọi Color Attribute trừ kênh mask, đặt mask làm Active/Default. False nếu không có kênh mask."""
    ca = me.color_attributes
    if ca.get(mask) is None:
        return False
    for a in [a for a in ca if a.name != mask]:
        ca.remove(a)
    for attr in ("active_color_name", "default_color_name"):
        try: setattr(ca, attr, mask)
        except Exception: pass
    return True

def _strip_all_colors(me):
    ca = me.color_attributes
    for a in list(ca):
        ca.remove(a)

def _strip_animation(ob):
    """Bản copy tạm không được mang animation: object copy() giữ nguyên action (và shape key action) của bản gốc,
    nếu không gỡ thì FBX bị ghi thêm AnimStack và Unreal import ra animation."""
    try: ob.animation_data_clear()
    except Exception: pass
    d = getattr(ob, "data", None)
    if d is not None:
        try: d.animation_data_clear()
        except Exception: pass
        sk = getattr(d, "shape_keys", None)
        if sk is not None:
            try: sk.animation_data_clear()
            except Exception: pass

class NTT_OT_unreal_export_fbx(bpy.types.Operator):
    bl_idname = "ntt.unreal_export_fbx"
    bl_label = "Export FBX (Unreal)"
    bl_options = {'REGISTER'}
    @classmethod
    def poll(cls, context): return len(context.selected_objects) > 0
    def execute(self, context):
        scene = context.scene
        raw_dir = getattr(scene, "atlat_unreal_fbx_dir", " ")
        if not raw_dir:
            self.report({'ERROR'}, "Chưa nhập đường dẫn thư mục xuất FBX")
            return {'CANCELLED'}
        out_dir = bpy.path.abspath(raw_dir)
        try: os.makedirs(out_dir, exist_ok=True)
        except Exception as e:
            self.report({'ERROR'}, f"Không tạo được thư mục: {e}"); return {'CANCELLED'}
        if context.object is not None and context.object.mode != 'OBJECT': bpy.ops.object.mode_set(mode='OBJECT')
        root_objs = [o for o in context.selected_objects if not uecol_is_collision_name(o.name)]
        mask, errors = _fbx_preflight(scene, root_objs)
        if errors:
            lines = ["EXPORT FBX BỊ CHẶN: object thiếu/sai kênh '%s'. Sửa hết rồi export lại (chưa export module nào)." % mask, ""]
            n = 0
            for cname, msgs in errors:
                lines.append("[%s]  %d object lỗi" % (cname, len(msgs)))
                lines.extend("   - " + m for m in msgs)
                lines.append("")
                n += len(msgs)
            txt = bpy.data.texts.get(FBX_REPORT_TEXT) or bpy.data.texts.new(FBX_REPORT_TEXT)
            txt.clear(); txt.write("\n".join(lines))
            names = ", ".join(c for c, _ in errors[:3]) + ("..." if len(errors) > 3 else "")
            self.report({'ERROR'}, "Không export: %d object lỗi '%s' ở %d module (%s). Chi tiết: Text Editor > %s" % (n, mask, len(errors), names, FBX_REPORT_TEXT))
            return {'CANCELLED'}
        processed = 0; skipped = []
        for root_obj in root_objs:
            coll = None
            for c in root_obj.users_collection:
                if c.name == root_obj.name: coll = c; break
            if coll is None: skipped.append(root_obj.name); continue
            ok = self._export_one_collection(context, coll, root_obj, out_dir)
            if ok: processed += 1
            else: skipped.append(coll.name)
        msg = f"Đã export {processed} file FBX vào {out_dir}."
        if skipped: msg += f" Bỏ qua: {', '.join(skipped)}"
        self.report({'INFO'}, msg)
        return {'FINISHED'}
    def _export_one_collection(self, context, coll, root_obj, out_dir):
        scene = context.scene
        ucs = scene.atlat_ue_col
        # Mesh thật: CHỪA UBX_/UCX_/USP_/UCP_ ra, không gom chúng vào mesh
        src_objs = [o for o in coll.objects if not uecol_is_collision_name(o.name)]
        if not src_objs: return False
        # Collision của root_obj (ở cùng collection, hoặc collection 'Collision', ở đâu cũng tìm theo tên)
        col_srcs = uecol_find_collisions_for_root(scene, root_obj.name) if ucs.export_with_collision else []
        root_world = root_obj.matrix_world.copy()
        col_worlds = {o: uecol_world_matrix(o) for o in col_srcs}
        convertible_types = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}
        temp_coll = bpy.data.collections.new("ATLAT_TEMP_EXPORT")
        scene.collection.children.link(temp_coll)
        dup_objs = []; dup_root = None; dup_cols = []; renamed = []
        try:
            for o in src_objs:
                if o.type not in convertible_types: continue
                new_obj = o.copy()
                if o.data is not None: new_obj.data = o.data.copy()
                _strip_animation(new_obj)
                temp_coll.objects.link(new_obj); dup_objs.append(new_obj)
                if o == root_obj: dup_root = new_obj
            if dup_root is None or not dup_objs: return False
            if dup_root.parent is not None:  # bỏ parent nhưng giữ nguyên vị trí world để collision khớp hệ toạ độ
                dup_root.parent = None; dup_root.matrix_world = root_world
            bpy.ops.object.select_all(action='DESELECT')
            for o in dup_objs: o.select_set(True)
            context.view_layer.objects.active = dup_root
            bpy.ops.object.convert(target='MESH')
            bpy.ops.object.select_all(action='DESELECT')
            for o in dup_objs: o.select_set(True)
            context.view_layer.objects.active = dup_root
            bpy.ops.object.join()
            dup_root.location = (0.0, 0.0, 0.0); dup_root.rotation_euler = (0.0, 0.0, 0.0); dup_root.scale = (1.0, 1.0, 1.0)
            if scene.atlat_fbx_matslot_only:
                if not _keep_only_mask(dup_root.data, atlat_mask_name(scene)):
                    return False          # đã qua preflight nên hiếm khi xảy ra; bỏ qua module này và báo trong "Bỏ qua"

            # Collision: KHÔNG join, chỉ copy rồi đưa về cùng hệ toạ độ với mesh (local của root)
            root_inv = root_world.inverted_safe()
            for o in col_srcs:
                n = o.copy(); n.data = o.data.copy()
                _strip_animation(n)
                if scene.atlat_fbx_matslot_only: _strip_all_colors(n.data)
                temp_coll.objects.link(n)
                n.parent = None; n.matrix_parent_inverse = Matrix.Identity(4)
                n.hide_viewport = False; n.hide_select = False
                try: n.hide_set(False)
                except Exception: pass
                n.matrix_world = root_inv @ col_worlds[o]
                dup_cols.append((n, o))

            # FBX lấy tên node theo tên object -> bản copy phải mang đúng tên gốc (không .001)
            # để Unreal ghép UCX_<Tên>_NN với mesh <Tên>. Tạm đổi tên bản gốc rồi trả lại ở finally.
            for dup, orig in [(dup_root, root_obj)] + dup_cols:
                old = orig.name
                renamed.append((orig, old))
                orig.name = old[:50] + "~ORIG"
                dup.name = old

            bpy.ops.object.select_all(action='DESELECT')
            dup_root.select_set(True)
            for n, _ in dup_cols: n.select_set(True)
            context.view_layer.objects.active = dup_root
            filepath = os.path.join(out_dir, coll.name + ".fbx")
            fbx_kwargs = dict(filepath=filepath, use_selection=True, mesh_smooth_type='SMOOTH_GROUP', axis_forward='-Y', axis_up='Z',
                              bake_anim=False,                 # mặc định của Blender là True -> ghi AnimStack, Unreal import ra animation
                              object_types={'MESH'},           # chỉ mesh (mesh chính + collision), không Empty/Armature/Camera/Light
                              add_leaf_bones=False)
            if 'colors_type' in bpy.ops.export_scene.fbx.get_rna_type().properties.keys():   # chỉ có từ Blender 3.4
                fbx_kwargs['colors_type'] = 'LINEAR' if scene.atlat_fbx_linear_color else 'SRGB'
            bpy.ops.export_scene.fbx(**fbx_kwargs)
            return True
        finally:
            mesh_data_to_remove = []
            for o in list(temp_coll.objects):
                if o.type == 'MESH' and o.data is not None: mesh_data_to_remove.append(o.data)
                bpy.data.objects.remove(o, do_unlink=True)
            for md in mesh_data_to_remove:
                if md.users == 0: bpy.data.meshes.remove(md)
            bpy.data.collections.remove(temp_coll)
            for orig, old in renamed:  # trả tên gốc (sau khi bản copy đã bị xóa nên tên đã trống)
                try: orig.name = old
                except Exception: pass

# ----------------------------------------------------------------------------- Export
@_sub_panel("ATLAT_PT_export", "Export", "ATLAT_PT_main", 'EXPORT')
def _ui_export(layout, context):
    pass

@_sub_panel("ATLAT_PT_ue_collision", "Collision (UBX/UCX)", "ATLAT_PT_export", 'MESH_CUBE')
def _ui_ue_collision(layout, context):
    atlat_draw_ue_collision(layout, context.scene)

@_sub_panel("ATLAT_PT_export_fbx", "Export FBX", "ATLAT_PT_export", 'EXPORT')
def _ui_export_fbx(layout, context):
    scene = context.scene
    layout.prop(scene, "atlat_unreal_fbx_dir", text="Thư mục")
    layout.prop(scene.atlat_ue_col, "export_with_collision")
    layout.prop(scene, "atlat_fbx_matslot_only")
    layout.prop(scene, "atlat_fbx_linear_color")
    layout.operator("ntt.unreal_export_fbx", icon='EXPORT', text="Export FBX")

@_sub_panel("ATLAT_PT_export_building", "Export Building (JSON)", "ATLAT_PT_export", 'FILE_TEXT')
def _ui_export_building(layout, context):
    scene = context.scene
    layout.prop(scene, "atlat_unreal_json_path", text="File")
    layout.operator("ntt.unreal_export_building", icon='EXPORT', text="Export Building")


# ---------------------------------------------------------------------------
# ĐĂNG KÝ (gọi từ __init__.py)
# ---------------------------------------------------------------------------
PROPERTY_GROUPS = (
    ATLAT_UECollisionSettings,
)
CLASSES = (
    OBJECT_OT_atlat_make_ue_collision,
    NTT_OT_unreal_export_building,
    NTT_OT_unreal_export_fbx,
)


def register_properties():
    bpy.types.Scene.atlat_ue_col = bpy.props.PointerProperty(type=ATLAT_UECollisionSettings)
    bpy.types.Scene.atlat_unreal_json_path = bpy.props.StringProperty(name="Đường dẫn JSON", subtype='FILE_PATH', default="//building.json")
    bpy.types.Scene.atlat_unreal_fbx_dir = bpy.props.StringProperty(name="Thư mục FBX", subtype='DIR_PATH', default="//")
    bpy.types.Scene.atlat_fbx_matslot_only = bpy.props.BoolProperty(
        name="Chỉ xuất Matslot", default=False,
        description="Trên bản copy tạm, xoá mọi kênh vertex color khác ngoài kênh Matslots (Mask Attribute) trước khi export. "
                    "Object gốc không bị đụng. Việc kiểm tra mọi object phải có Matslots luôn chạy, dù bật hay tắt tuỳ chọn này")
    bpy.types.Scene.atlat_fbx_linear_color = bpy.props.BoolProperty(
        name="Vertex color Linear", default=False,
        description="Xuất vertex color ở dạng Linear thay vì sRGB (mặc định sRGB như trước đây)")


def unregister_properties():
    for name in ('atlat_ue_col', 'atlat_unreal_json_path', 'atlat_unreal_fbx_dir', 'atlat_fbx_matslot_only', 'atlat_fbx_linear_color'):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)


def register_handlers():
    if atlat_uecol_depsgraph_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(atlat_uecol_depsgraph_handler)


def unregister_handlers():
    if atlat_uecol_depsgraph_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(atlat_uecol_depsgraph_handler)
