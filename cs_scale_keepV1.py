bl_info = {
    "name": "CS Scale Keep CI",
    "author": "NTT",
    "version": (1, 0, 0),
    "blender": (3, 0, 0),
    "location": "3D Viewport > Sidebar (N) > CS Scale",
    "description": "Đổi kích thước Module (Collection Source) mà các Collection Instance không đổi: "
                   "scale mesh cha của CS rồi apply, đồng thời scale nghịch đảo (theo trục local) cho mọi CI.",
    "category": "Object",
}

import bpy
from mathutils import Matrix, Vector

EPS = 1e-4

# Modifier tính theo đơn vị tuyệt đối: sau khi Apply scale vào mesh gốc, kết quả có thể khác
_ABS_LENGTH_MODIFIERS = {
    'BEVEL': "độ rộng Bevel", 'SOLIDIFY': "độ dày Solidify", 'DISPLACE': "Strength Displace",
    'ARRAY': "Constant/Object offset của Array", 'WIREFRAME': "độ dày Wireframe", 'SCREW': "Screw",
    'REMESH': "Voxel Size Remesh", 'WELD': "Distance Weld", 'SKIN': "Skin", 'SHRINKWRAP': "Offset Shrinkwrap",
    'NODES': "Geometry Nodes",
}


# ---------------------------------------------------------------- Dimensions <-> Scale (liên động)
# base = kích thước mesh cha lúc chọn module (scale object luôn là 1). dim = base * scale, scale = dim / base.

def dim_from_scale(base, scale):
    return tuple(b * s for b, s in zip(base, scale))

def scale_from_dim(base, dim, scale):
    """Chỉ đổi những trục thực sự khác đi (tránh trôi số). Trục có base ~ 0 (mesh phẳng) không quy đổi được -> giữ scale."""
    out = []
    for b, d, s in zip(base, dim, scale):
        if b <= 1e-9:
            out.append(s)
            continue
        n = d / b
        out.append(n if abs(n - s) > 1e-6 * max(1.0, abs(n)) else s)
    return tuple(out)

_lock = [False]

def _on_scale_changed(self, context):
    if _lock[0]:
        return
    _lock[0] = True
    try:
        self.csk_dim = dim_from_scale(self.csk_base_dim, self.csk_scale)
    finally:
        _lock[0] = False

def _on_dim_changed(self, context):
    if _lock[0]:
        return
    _lock[0] = True
    try:
        self.csk_scale = scale_from_dim(self.csk_base_dim, self.csk_dim, self.csk_scale)
        self.csk_dim = dim_from_scale(self.csk_base_dim, self.csk_scale)   # trục không quy đổi được trả về đúng giá trị
    finally:
        _lock[0] = False

def capture_base(scene):
    """Đọc lại kích thước mesh cha làm mốc, đưa Scale về 1 và Dimensions về đúng kích thước hiện tại."""
    P = scene.csk_module
    base = tuple(P.dimensions) if P is not None else (0.0, 0.0, 0.0)
    _lock[0] = True
    try:
        scene.csk_base_dim = base
        scene.csk_scale = (1.0, 1.0, 1.0)
        scene.csk_dim = base
    finally:
        _lock[0] = False

def _on_module_changed(self, context):
    capture_base(self)


# ---------------------------------------------------------------- tìm dữ liệu

def get_cs(module_obj):
    """Collection Source = collection cùng tên với mesh cha."""
    if module_obj is None:
        return None
    return bpy.data.collections.get(module_obj.name)

def find_instances(cs):
    """Mọi Collection Instance dùng cs (kể cả CI nằm lồng trong collection khác, vì xét toàn bộ file)."""
    return [o for o in bpy.data.objects
            if o.instance_type == 'COLLECTION' and o.instance_collection == cs and o.users_collection]

def _is_identity_rotation_scale(obj):
    m3 = obj.matrix_world.to_3x3()
    return all(abs(m3[i][j] - (1.0 if i == j else 0.0)) < EPS for i in range(3) for j in range(3))

def _has_shear(m):
    cols = [m.col[i].to_3d() for i in range(3)]
    if any(c.length < 1e-12 for c in cols):
        return True
    cols = [c.normalized() for c in cols]
    return max(abs(cols[0].dot(cols[1])), abs(cols[0].dot(cols[2])), abs(cols[1].dot(cols[2]))) > 1e-3


# ---------------------------------------------------------------- kiểm tra trước khi chạy

def validate(context, module_obj, f):
    """Trả về (lỗi:list[str], cảnh báo:list[str], dữ liệu). Có lỗi thì KHÔNG đổi gì cả."""
    errors, warns = [], []
    if module_obj is None:
        return ["Chưa chọn mesh cha của module."], warns, None
    P = module_obj
    if context.mode != 'OBJECT':
        errors.append("Hãy chuyển về Object Mode.")
    if P.type != 'MESH':
        errors.append("'%s' không phải Mesh." % P.name)
        return errors, warns, None
    cs = get_cs(P)
    if cs is None:
        errors.append("Không có Collection nào cùng tên '%s' (Collection Source)." % P.name)
        return errors, warns, None
    base = context.scene.csk_base_dim
    if any(abs(P.dimensions[i] - base[i]) > 1e-4 * max(1.0, base[i]) for i in range(3)):
        errors.append("Kích thước mesh cha đã đổi so với lúc chọn module. Bấm nút làm mới (cạnh ô Module) rồi nhập lại.")
    if any(not (v > 1e-6) or v != v or v == float('inf') for v in f):
        errors.append("Hệ số scale phải là số dương hợp lệ (hiện tại %s)." % (tuple(round(v, 5) for v in f),))
    if P.library is not None or cs.library is not None or P.data.library is not None:
        errors.append("Mesh cha / Collection nguồn là dữ liệu Link (chỉ đọc).")
    if P.parent is not None:
        errors.append("Mesh cha không được có Parent.")
    if not _is_identity_rotation_scale(P):
        errors.append("Mesh cha phải có Rotation 0 0 0 và Scale 1 1 1 (kể cả Delta Transform).")
    if P.data.users > 1:
        errors.append("Mesh data của '%s' đang dùng chung với object khác (%d user). Hãy Make Single User trước." % (P.name, P.data.users))

    # mọi object của CS phải là con cháu của mesh cha, nếu không nó sẽ KHÔNG được scale theo
    descendants = set(P.children_recursive)
    orphans = [o.name for o in cs.all_objects if o != P and o not in descendants]
    if P.name not in cs.all_objects:
        errors.append("Mesh cha '%s' không nằm trong Collection '%s'." % (P.name, cs.name))
    if orphans:
        errors.append("%d object trong '%s' chưa parent vào '%s': %s%s" % (
            len(orphans), cs.name, P.name, ", ".join(orphans[:10]), "..." if len(orphans) > 10 else ""))

    cis = find_instances(cs)
    ro = [o.name for o in cis if o.library is not None]
    if ro:
        errors.append("%d Collection Instance là dữ liệu Link (chỉ đọc): %s" % (len(ro), ", ".join(ro[:10])))

    # object con trực tiếp: sau khi scale không được bị méo (shear) vì Blender không lưu được
    if not errors:
        context.view_layer.update()
        A = Matrix.Translation(P.matrix_world.translation) @ Matrix.Diagonal((f[0], f[1], f[2], 1.0)) @ \
            Matrix.Translation(-P.matrix_world.translation)
        sheared = [c.name for c in P.children if _has_shear(A @ c.matrix_world)]
        if sheared:
            errors.append("Scale không đều sẽ làm méo (shear) %d object con vì chúng đang xoay lệch trục: %s%s. "
                          "Dùng scale đều, hoặc xoay chúng theo bội số 90°." % (
                              len(sheared), ", ".join(sheared[:10]), "..." if len(sheared) > 10 else ""))

    # cảnh báo (không chặn)
    mods = []
    for o in [P] + list(P.children_recursive):
        if o.type == 'MESH':
            for m in o.modifiers:
                if m.type in _ABS_LENGTH_MODIFIERS:
                    mods.append("%s: %s (%s)" % (o.name, m.name, _ABS_LENGTH_MODIFIERS[m.type]))
    if mods:
        warns.append("Modifier tính theo đơn vị tuyệt đối, hãy kiểm tra lại hình dạng sau khi apply: " + "; ".join(mods[:8]) + ("..." if len(mods) > 8 else ""))
    if getattr(context.scene, "atlat_cn_live_update", False):
        warns.append("Live Update của tienich_atlat đang BẬT: nó có thể tính lại instance_offset theo anchor cũ. "
                     "Nên tắt Live trước khi chạy rồi Set Anchor lại.")
    anim = [o.name for o in cis if o.animation_data and o.animation_data.action]
    if anim:
        warns.append("%d CI có animation, scale được đổi nhưng keyframe sẽ ghi đè: %s" % (len(anim), ", ".join(anim[:6])))
    return errors, warns, (P, cs, cis)


# ---------------------------------------------------------------- thực thi

def apply_module_scale(context, P, cs, cis, f):
    fx, fy, fz = f
    view_layer = context.view_layer
    view_layer.update()
    L = P.matrix_world.translation.copy()
    F4 = Matrix.Diagonal((fx, fy, fz, 1.0))
    A = Matrix.Translation(L) @ F4 @ Matrix.Translation(-L)      # scale quanh gốc mesh cha

    # 1) ghi nhớ world matrix của các object con trực tiếp (con cháu đi theo cha nên không cần chạm)
    kids = [(c, c.matrix_world.copy()) for c in P.children]

    # 2) scale hình học mesh cha quanh origin của nó (tương đương scale rồi Apply) - gồm cả shape key
    me = P.data
    me.transform(F4, shape_keys=True)
    me.update()

    # 3) object con: dời/scale theo module (world = A @ world cũ), giữ nguyên quan hệ với mesh cha
    for c, W in kids:
        c.matrix_world = A @ W

    # 4) CI: scale nghịch đảo từng trục LOCAL, nhân chia trên scale hiện có nên giữ nguyên mọi chỉnh sửa tay
    for ci in cis:
        s = ci.scale
        ci.scale = (s[0] / fx, s[1] / fy, s[2] / fz)

    # 5) instance_offset co theo cùng phép biến đổi quanh gốc mesh cha, nếu không CI bị trượt vị trí
    o = cs.instance_offset
    cs.instance_offset = (L.x + fx * (o[0] - L.x), L.y + fy * (o[1] - L.y), L.z + fz * (o[2] - L.z))
    view_layer.update()
    return len(kids)


class CSK_OT_run(bpy.types.Operator):
    bl_idname = "csk.run"
    bl_label = "Run"
    bl_description = ("Scale module (mesh cha + object con) theo hệ số, apply vào mesh, đồng thời scale nghịch đảo "
                      "theo trục local cho mọi Collection Instance để building không đổi")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return context.scene.csk_module is not None

    def execute(self, context):
        sc = context.scene
        f = tuple(sc.csk_scale)
        errors, warns, data = validate(context, sc.csk_module, f)
        if errors:
            for e in errors:
                self.report({'ERROR'}, e)
            return {'CANCELLED'}
        P, cs, cis = data
        if all(abs(v - 1.0) < 1e-9 for v in f):
            self.report({'INFO'}, "Hệ số đều bằng 1, không có gì để làm.")
            return {'CANCELLED'}
        n_kids = apply_module_scale(context, P, cs, cis, f)
        for w in warns:
            self.report({'WARNING'}, w)
        self.report({'INFO'}, "'%s' x(%.4g, %.4g, %.4g): %d CI đã bù ngược, %d object con đã chuyển, instance_offset đã cập nhật." % (
            P.name, f[0], f[1], f[2], len(cis), n_kids))
        capture_base(sc)      # mốc mới = kích thước sau khi scale; Scale về 1 để khỏi bấm Run hai lần ra hệ số cũ
        return {'FINISHED'}


class CSK_OT_refresh(bpy.types.Operator):
    bl_idname = "csk.refresh"
    bl_label = "Làm mới kích thước"
    bl_description = "Đọc lại Dimensions hiện tại của mesh cha (Scale về 1)"

    @classmethod
    def poll(cls, context):
        return context.scene.csk_module is not None

    def execute(self, context):
        capture_base(context.scene)
        return {'FINISHED'}


class CSK_PT_panel(bpy.types.Panel):
    bl_label = "CS Scale (giữ nguyên CI)"
    bl_idname = "CSK_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "CS Scale"

    def draw(self, context):
        layout = self.layout
        sc = context.scene
        row = layout.row(align=True)
        row.prop(sc, "csk_module", text="Module")
        row.operator("csk.refresh", text="", icon='FILE_REFRESH')
        P = sc.csk_module
        if P is not None:
            cs = get_cs(P)
            if cs is None:
                layout.label(text="Không có Collection cùng tên", icon='ERROR')
            else:
                n = len(find_instances(cs))
                layout.label(text="CS: %s   |   %d CI" % (cs.name, n), icon='OUTLINER_COLLECTION')
        col = layout.column(align=True)
        col.label(text="Dimensions")
        row = col.row(align=True)
        for i, axis in enumerate("XYZ"):
            row.prop(sc, "csk_dim", index=i, text=axis)
        col.label(text="Scale")
        row = col.row(align=True)
        for i, axis in enumerate("XYZ"):
            row.prop(sc, "csk_scale", index=i, text=axis)
        layout.operator("csk.run", icon='PLAY')


classes = (CSK_OT_run, CSK_OT_refresh, CSK_PT_panel)

def _poll_mesh(self, obj):
    return obj.type == 'MESH'

def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.csk_module = bpy.props.PointerProperty(
        name="Module", type=bpy.types.Object, poll=_poll_mesh, update=_on_module_changed,
        description="Mesh cha của module, trùng tên với Collection Source")
    bpy.types.Scene.csk_base_dim = bpy.props.FloatVectorProperty(
        name="Kích thước gốc", size=3, default=(0.0, 0.0, 0.0), options={'HIDDEN'})
    bpy.types.Scene.csk_scale = bpy.props.FloatVectorProperty(
        name="Scale", size=3, default=(1.0, 1.0, 1.0), min=0.0001, precision=5, update=_on_scale_changed,
        description="Hệ số đổi kích thước module theo trục X Y Z (CI sẽ được scale nghịch đảo). Đổi ở đây thì Dimensions tự đổi theo")
    bpy.types.Scene.csk_dim = bpy.props.FloatVectorProperty(
        name="Dimensions", size=3, default=(0.0, 0.0, 0.0), min=0.0, subtype='XYZ_LENGTH', precision=4, update=_on_dim_changed,
        description="Kích thước mong muốn của mesh cha. Đổi ở đây thì Scale tự đổi theo")

def unregister():
    del bpy.types.Scene.csk_dim
    del bpy.types.Scene.csk_scale
    del bpy.types.Scene.csk_base_dim
    del bpy.types.Scene.csk_module
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
