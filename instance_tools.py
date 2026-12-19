"""Instance Tools: Create Collection, Snap Instance, Instance Tools, Ghép Sát Lưới, Align Location, Collection nguồn bị move."""

import bpy
from mathutils import Vector, Matrix
from .common import (
    safe_world_quat,
    VALID_TYPES,
    ensure_collection_in_view_layer,
    get_collection_instance_vertices,
    get_scene_collections,
    get_world_vertices,
    instance_has_real_source,
    is_collection_instance,
    is_instance_empty,
    is_valid_for_align,
    strip_dup_suffix,
)
from .ui_base import _sub_panel


# ---------------------------------------------------------------------------
# BAKE / LIVE
# ---------------------------------------------------------------------------
_ATLAT_CN_ANCHOR_KEY = "atlat_cn_anchor_const"

_ATLAT_CN_REF_KEY = "atlat_cn_bake_ref"

_atlat_cn_bake_lock = False

def atlat_get_collection_center(coll):
    objs = coll.objects
    if len(objs) == 0:
        return None
    total = Vector((0.0, 0.0, 0.0))
    count = 0
    for o in objs:
        total = total + o.matrix_world.translation
        count += 1
    if count == 0:
        return None
    return total / count

def atlat_cn_set_anchor(coll):
    center = atlat_get_collection_center(coll)
    if center is None:
        return False
    c = Vector(coll.instance_offset) - center
    coll[_ATLAT_CN_ANCHOR_KEY] = (c.x, c.y, c.z)
    if _ATLAT_CN_REF_KEY in coll:
        del coll[_ATLAT_CN_REF_KEY]
    return True

def atlat_cn_set_anchor_at_origin(context, coll):
    """Set Anchor như cũ, nhưng nếu Collection nguồn đang không ở gốc thì tự làm đúng quy trình thủ công:
    dời cả module về gốc (tâm = 0) -> chốt anchor -> trả đúng vị trí cũ.
    Chỉ dời với Collection nguồn thật sự (đang được dùng làm instance_collection); Collection khác
    (Scene Collection, collection thường) vẫn chỉ chốt anchor, không dời gì để không động vào object khác.
    Trả về (ok, đã_dời)."""
    center = atlat_get_collection_center(coll)
    if center is None:
        return False, False
    scene = context.scene
    if (coll == scene.collection or coll not in atlat_cn_get_tracked_collections()
            or center.length < 1e-6):
        return atlat_cn_set_anchor(coll), False

    members = set(coll.objects)
    # chỉ dời object "gốc" của cây Parent trong collection (con đi theo cha, không dời hai lần)
    tops = [o for o in coll.objects if o.parent is None or o.parent not in members]
    saved = [(o, o.matrix_world.copy()) for o in tops]
    view_layer = context.view_layer
    ok = False
    try:
        for o, m in saved:
            m2 = m.copy()
            m2.translation = m.translation - center
            o.matrix_world = m2
        view_layer.update()      # handler Live (nếu bật) chạy y như khi dời tay
        if getattr(scene, "atlat_cn_live_update", False):
            atlat_bake_collection_offset(coll)   # chắc chắn offset đã đồng bộ với vị trí mới như handler sẽ làm
        ok = atlat_cn_set_anchor(coll)
    finally:
        for o, m in saved:
            o.matrix_world = m   # trả đúng ma trận gốc, không cộng trừ nên không trôi số
        view_layer.update()
    return ok, True

def atlat_bake_collection_offset(coll):
    center = atlat_get_collection_center(coll)
    if center is None:
        return False
    anchor_raw = coll.get(_ATLAT_CN_ANCHOR_KEY, None)
    if anchor_raw is None:
        atlat_cn_set_anchor(coll)
        return False
    c = Vector(anchor_raw)
    target = center + c
    current = Vector(coll.instance_offset)
    if (target - current).length > 1e-6:
        coll.instance_offset = target
        return True
    return False

def atlat_cn_get_tracked_collections():
    tracked = set()
    for o in bpy.data.objects:
        if is_collection_instance(o):
            tracked.add(o.instance_collection)
    return tracked

def atlat_cn_live_handler(scene, depsgraph=None):
    global _atlat_cn_bake_lock
    if _atlat_cn_bake_lock:
        return
    try:
        _atlat_cn_bake_lock = True
        for coll in atlat_cn_get_tracked_collections():
            atlat_bake_collection_offset(coll)
    finally:
        _atlat_cn_bake_lock = False

@bpy.app.handlers.persistent
def atlat_cn_on_load_post(dummy):
    scene = bpy.context.scene
    live_on = getattr(scene, "atlat_cn_live_update", False) if scene else False
    for coll in atlat_cn_get_tracked_collections():
        if coll.get(_ATLAT_CN_ANCHOR_KEY, None) is None:
            atlat_cn_set_anchor(coll)
    if live_on:
        if atlat_cn_live_handler not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(atlat_cn_live_handler)
    else:
        if atlat_cn_live_handler in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(atlat_cn_live_handler)

def _atlat_cn_live_update_toggled(self, context):
    if self.atlat_cn_live_update:
        for coll in atlat_cn_get_tracked_collections():
            if coll.get(_ATLAT_CN_ANCHOR_KEY, None) is None:
                atlat_cn_set_anchor(coll)
        if atlat_cn_live_handler not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(atlat_cn_live_handler)
    else:
        if atlat_cn_live_handler in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(atlat_cn_live_handler)

class OBJECT_OT_atlat_cn_set_anchor(bpy.types.Operator):
    bl_idname = "object.atlat_cn_set_anchor"
    bl_label = "Chốt hiện trạng (Set Anchor)"
    bl_description = "Chốt HIỆN TRẠNG làm chuẩn cho các Collection chứa object đang chọn."
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects) > 0

    def execute(self, context):
        colls = set()
        for o in context.selected_objects:
            for c in o.users_collection:
                colls.add(c)
        if not colls:
            self.report({'WARNING'}, "Không tìm thấy Collection nào chứa object đang chọn")
            return {'CANCELLED'}
        n = moved = 0
        for c in colls:
            ok, did_move = atlat_cn_set_anchor_at_origin(context, c)
            n += 1 if ok else 0
            moved += 1 if did_move else 0
        extra = f" ({moved} collection đã được đưa về gốc để chốt rồi trả lại vị trí cũ)" if moved else ""
        self.report({'INFO'}, f"Đã chốt hiện trạng cho {n} Collection.{extra}")
        return {'FINISHED'}

class OBJECT_OT_atlat_cn_zero_offset(bpy.types.Operator):
    bl_idname = "object.atlat_cn_zero_offset"
    bl_label = "Xoá Offset (Zero Offset)"
    bl_description = "CỨU HỘ khi instance_offset đã bị sai/rác."
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects) > 0

    def execute(self, context):
        colls = set()
        for o in context.selected_objects:
            for c in o.users_collection:
                colls.add(c)
        if not colls:
            self.report({'WARNING'}, "Không tìm thấy Collection nào chứa object đang chọn")
            return {'CANCELLED'}
        n = 0
        for c in colls:
            c.instance_offset = (0.0, 0.0, 0.0)
            atlat_cn_set_anchor(c)
            n += 1
        self.report({'INFO'}, f"Đã xoá offset và chốt lại neo cho {n} Collection.")
        return {'FINISHED'}

class OBJECT_OT_atlat_cn_bake(bpy.types.Operator):
    bl_idname = "object.atlat_cn_bake"
    bl_label = "Bake Collection Nguồn"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects) > 0

    def execute(self, context):
        colls = set()
        for o in context.selected_objects:
            for c in o.users_collection:
                colls.add(c)
        if not colls:
            self.report({'WARNING'}, "Không tìm thấy Collection nào chứa object đang chọn")
            return {'CANCELLED'}
        changed = 0
        for c in colls:
            if atlat_bake_collection_offset(c):
                changed += 1
        self.report({'INFO'}, f"Đã Bake {changed}/{len(colls)} Collection nguồn.")
        return {'FINISHED'}

# ---------------------------------------------------------------------------
# SWAP SOURCE
# ---------------------------------------------------------------------------
def _atlat_swap_source_poll(self, obj):
    return is_collection_instance(obj)

class ATLAT_SwapListItem(bpy.types.PropertyGroup):
    obj: bpy.props.PointerProperty(name="Nguồn", type=bpy.types.Object, poll=_atlat_swap_source_poll)
    count: bpy.props.IntProperty(name="Lặp", default=1, min=1, max=99)

# ---------------------------------------------------------------------------
# GHÉP SÁT LƯỚI
# ---------------------------------------------------------------------------
def get_origin_z(obj, ref_quat=None):
    origin_world = obj.matrix_world.translation
    if ref_quat is not None:
        inv_rot = ref_quat.inverted().to_matrix()
        origin_world = inv_rot @ origin_world
    return origin_world.z

def get_grid_bbox(obj, depsgraph, horizontal_axis='Y', ref_quat=None):
    if is_collection_instance(obj): points = get_collection_instance_vertices(obj, depsgraph)
    else: points = get_world_vertices(obj, depsgraph)
    if not points: return None
    if ref_quat is not None:
        inv_rot = ref_quat.inverted().to_matrix()
        points = [inv_rot @ p for p in points]
    h_index = 0 if horizontal_axis == 'X' else 1
    hs = [p[h_index] for p in points]
    zs = [p[2] for p in points]
    return {'minh': min(hs), 'maxh': max(hs), 'minz': min(zs), 'maxz': max(zs)}

def get_full_local_bbox(obj, depsgraph, ref_quat=None):
    if is_collection_instance(obj): points = get_collection_instance_vertices(obj, depsgraph)
    else: points = get_world_vertices(obj, depsgraph)
    if not points: return None
    if ref_quat is not None:
        inv_rot = ref_quat.inverted().to_matrix()
        points = [inv_rot @ p for p in points]
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    return {'minx': min(xs), 'maxx': max(xs), 'miny': min(ys), 'maxy': max(ys), 'minz': min(zs), 'maxz': max(zs)}

class OBJECT_OT_atlat_align_grid(bpy.types.Operator):
    bl_idname = "object.atlat_align_grid"
    bl_label = "Ghép Sát Lưới"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects) >= 2

    def execute(self, context):
        scene = context.scene
        tol = scene.atlat_row_tolerance
        h_axis_full = scene.atlat_grid_horizontal_axis
        h_axis = h_axis_full[0]
        h_sign = h_axis_full[1]
        use_global = scene.atlat_grid_use_global
        depsgraph = context.evaluated_depsgraph_get()
        objects = [o for o in context.selected_objects if is_valid_for_align(o)]
        if len(objects) < 2:
            self.report({'ERROR'}, "Cần chọn ít nhất 2 object hợp lệ")
            return {'CANCELLED'}
        ref_quat = None
        if not use_global:
            ref_obj = context.active_object if context.active_object in objects else objects[0]
            ref_quat = safe_world_quat(ref_obj)
        bbox = {}
        for obj in objects:
            b = get_grid_bbox(obj, depsgraph, h_axis, ref_quat)
            if b is not None: bbox[obj] = b
        objects = [o for o in objects if o in bbox]
        if len(objects) < 2:
            self.report({'ERROR'}, "Không đủ object hợp lệ")
            return {'CANCELLED'}
        origin_z = {o: get_origin_z(o, ref_quat) for o in objects}
        sorted_objs = sorted(objects, key=lambda o: origin_z[o])
        rows = []
        current_row = []
        current_row_z = None
        for obj in sorted_objs:
            z = origin_z[obj]
            if current_row_z is None or abs(z - current_row_z) <= tol:
                current_row.append(obj)
                if current_row_z is None: current_row_z = z
            else:
                rows.append(current_row)
                current_row = [obj]
                current_row_z = z
        if current_row: rows.append(current_row)
        for row in rows:
            if h_sign == '-': row.sort(key=lambda o: bbox[o]['minh'])
            else: row.sort(key=lambda o: bbox[o]['maxh'], reverse=True)
        def move_obj(obj, dh=0.0, dz=0.0):
            if h_axis == 'X': delta_local = Vector((dh, 0.0, dz))
            else: delta_local = Vector((0.0, dh, dz))
            delta_world = (ref_quat.to_matrix() @ delta_local) if ref_quat is not None else delta_local
            mw = obj.matrix_world.copy()
            mw.translation += delta_world
            obj.matrix_world = mw
            bbox[obj]['minh'] += dh; bbox[obj]['maxh'] += dh
            bbox[obj]['minz'] += dz; bbox[obj]['maxz'] += dz
        def snap_row_h(row):
            for k in range(1, len(row)):
                prev_obj = row[k - 1]; cur_obj = row[k]
                if h_sign == '-': dh = bbox[prev_obj]['maxh'] - bbox[cur_obj]['minh']
                else: dh = bbox[prev_obj]['minh'] - bbox[cur_obj]['maxh']
                if abs(dh) > 1e-9: move_obj(cur_obj, dh=dh)
        def flatten_row_z(row):
            anchor = row[0]; target_minz = bbox[anchor]['minz']
            for obj in row[1:]:
                dz = target_minz - bbox[obj]['minz']
                if abs(dz) > 1e-9: move_obj(obj, dz=dz)
        count = 0
        if rows:
            snap_row_h(rows[0]); flatten_row_z(rows[0]); count += len(rows[0])
        for i in range(1, len(rows)):
            flatten_row_z(rows[i])
            max_z_below = max(bbox[obj]['maxz'] for obj in rows[i - 1])
            min_z_above = bbox[rows[i][0]]['minz']
            dz = max_z_below - min_z_above
            if abs(dz) > 1e-9:
                for obj in rows[i]: move_obj(obj, dz=dz)
            snap_row_h(rows[i]); count += len(rows[i])
        mode_label = "Global" if use_global else "Local"
        self.report({'INFO'}, f"Đã ghép sát {count} object theo {len(rows)} hàng ({mode_label})")
        return {'FINISHED'}

# ---------------------------------------------------------------------------
# ALIGN LOCATION
# ---------------------------------------------------------------------------
class OBJECT_OT_atlat_align_location(bpy.types.Operator):
    bl_idname = "object.atlat_align_location"
    bl_label = "Align Location"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects) > 1 and context.active_object is not None

    def execute(self, context):
        scene = context.scene
        axes = (scene.atlat_align_x, scene.atlat_align_y, scene.atlat_align_z)
        use_global = scene.atlat_align_use_global
        if not any(axes):
            self.report({"WARNING"}, "Chọn ít nhất 1 trục (X, Y hoặc Z) để căn chỉnh")
            return {"CANCELLED"}
        active = context.active_object
        objects = [o for o in context.selected_objects if o != active]
        if use_global: orientation = Matrix.Identity(3)
        else: orientation = safe_world_quat(active).to_matrix()
        orientation_inv = orientation.transposed()
        active_local = orientation_inv @ active.matrix_world.translation
        targets = {}
        for axis_index, enabled in enumerate(axes):
            if enabled: targets[axis_index] = active_local[axis_index]
        for obj in objects:
            obj_local = orientation_inv @ obj.matrix_world.translation
            delta_local = Vector((0.0, 0.0, 0.0))
            moved = False
            for axis_index, target in targets.items():
                delta = target - obj_local[axis_index]
                if abs(delta) > 1e-9:
                    delta_local[axis_index] = delta
                    moved = True
            if moved:
                world_offset = orientation @ delta_local
                new_matrix = obj.matrix_world.copy()
                new_matrix.translation += world_offset
                obj.matrix_world = new_matrix
        self.report({"INFO"}, f"Đã căn chỉnh {len(objects)} object về Active '{active.name}'")
        return {"FINISHED"}

# ---------------------------------------------------------------------------
# INSTANCE TOOLS
# ---------------------------------------------------------------------------
class OBJECT_OT_atlat_drill_into_instance(bpy.types.Operator):
    bl_idname = "object.atlat_drill_into_instance"
    bl_label = "Drill Into Instance"
    bl_options = {'REGISTER', 'UNDO'}
    mode: bpy.props.EnumProperty(name="Chế độ", items=[('SOURCE', "Theo Collection Source", " "), ('NAME_MATCH', "Theo Tên Trùng (Scene)", " ")], default='SOURCE')
    instance_names_cache: bpy.props.StringProperty(default=" ", options={'HIDDEN', 'SKIP_SAVE'})
    _SEP = "\u0001"

    @classmethod
    def poll(cls, context):
        for obj in context.selected_objects:
            if is_instance_empty(obj): return True
        return False

    def _get_instances(self, context):
        if self.instance_names_cache:
            names = self.instance_names_cache.split(self._SEP)
            objs = [bpy.data.objects.get(n) for n in names]
            return [o for o in objs if o is not None and is_instance_empty(o)]
        return [o for o in context.selected_objects if is_instance_empty(o)]

    def invoke(self, context, event):
        instances = [o for o in context.selected_objects if is_instance_empty(o)]
        self.instance_names_cache = self._SEP.join(o.name for o in instances)
        has_source = any(instance_has_real_source(context, inst) for inst in instances)
        if not has_source: self.mode = 'NAME_MATCH'
        return self.execute(context)

    def draw(self, context):
        layout = self.layout
        instances = self._get_instances(context)
        has_source = any(instance_has_real_source(context, inst) for inst in instances)
        col = layout.column(align=True)
        row1 = col.row(align=True); row1.enabled = has_source; row1.prop_enum(self, "mode", 'SOURCE')
        row2 = col.row(align=True); row2.prop_enum(self, "mode", 'NAME_MATCH')
        if not has_source: col.label(text="Instance không có Source (dùng Tên Trùng)", icon='ERROR')

    def execute(self, context):
        instances = self._get_instances(context)
        if not instances:
            self.report({'ERROR'}, "Không có Collection Instance nào được chọn")
            return {'CANCELLED'}
        has_source = any(instance_has_real_source(context, inst) for inst in instances)
        mode = self.mode
        if mode == 'SOURCE' and not has_source:
            mode = 'NAME_MATCH'; self.mode = 'NAME_MATCH'
        if mode == 'SOURCE': return self._execute_source(context, instances)
        else: return self._execute_name_match(context, instances)

    def _execute_source(self, context, instances):
        valid_instances = [inst for inst in instances if instance_has_real_source(context, inst)]
        if not valid_instances:
            self.report({'ERROR'}, "Các Instance được chọn không có Collection Source thật sự trong Scene")
            return {'CANCELLED'}
        view_layer = context.view_layer
        target_objects = []
        for inst in valid_instances:
            collection = inst.instance_collection
            target_obj = None
            fallback_obj = None
            base_name = strip_dup_suffix(collection.name)
            named_match = None
            named_match_fallback = None
            for child_obj in collection.all_objects:
                if child_obj.type in VALID_TYPES:
                    if fallback_obj is None: fallback_obj = child_obj
                    is_named_match = strip_dup_suffix(child_obj.name) == base_name
                    if is_named_match and named_match_fallback is None:
                        named_match_fallback = child_obj
                    if child_obj.name in view_layer.objects:
                        if is_named_match:
                            named_match = child_obj
                            break
                        if target_obj is None:
                            target_obj = child_obj
            if named_match is not None:
                target_obj = named_match
            if target_obj is None and (named_match_fallback is not None or fallback_obj is not None):
                if ensure_collection_in_view_layer(context, collection):
                    view_layer = context.view_layer
                    for child_obj in collection.all_objects:
                        if child_obj.type in VALID_TYPES and child_obj.name in view_layer.objects:
                            if strip_dup_suffix(child_obj.name) == base_name:
                                target_obj = child_obj; break
                            if target_obj is None:
                                target_obj = child_obj
            if target_obj:
                if target_obj.hide_viewport: target_obj.hide_viewport = False
                if target_obj.hide_render: target_obj.hide_render = False
                try:
                    if target_obj.hide_get(): target_obj.hide_set(False)
                except Exception: pass
                for col in target_obj.users_collection:
                    if col.hide_viewport: col.hide_viewport = False
                target_objects.append(target_obj)
        if not target_objects:
            self.report({'ERROR'}, "Không có object hình học nào chọn được trong View Layer hiện tại.")
            return {'CANCELLED'}
        bpy.ops.object.select_all(action='DESELECT')
        selected_objects = []
        for obj in target_objects:
            try: obj.select_set(True); selected_objects.append(obj)
            except RuntimeError: pass
        if not selected_objects:
            self.report({'ERROR'}, "Không thể chọn object nào")
            return {'CANCELLED'}
        context.view_layer.objects.active = selected_objects[0]
        try: bpy.ops.outliner.show_active()
        except Exception: pass
        self.report({'INFO'}, f"[Theo Source] Đã drill và chọn {len(selected_objects)} object hình học.")
        return {'FINISHED'}

    def _execute_name_match(self, context, instances):
        base_names = set()
        for inst in instances:
            if inst.instance_collection is not None: base_names.add(strip_dup_suffix(inst.instance_collection.name))
            else: base_names.add(strip_dup_suffix(inst.name))
        if not base_names:
            self.report({'ERROR'}, "Không xác định được tên để tìm kiếm")
            return {'CANCELLED'}
        scene_collections = get_scene_collections(context.scene)
        matched_objects = set()
        for col in scene_collections:
            if strip_dup_suffix(col.name) in base_names:
                if ensure_collection_in_view_layer(context, col): pass
                for obj in col.all_objects: matched_objects.add(obj)
        for obj in context.scene.objects:
            if strip_dup_suffix(obj.name) in base_names: matched_objects.add(obj)
        if not matched_objects:
            self.report({'WARNING'}, f"Không tìm thấy Object/Collection nào trùng tên: {', '.join(sorted(base_names))}")
            return {'CANCELLED'}
        view_layer = context.view_layer
        bpy.ops.object.select_all(action='DESELECT')
        active_set = False; selected_count = 0
        for obj in matched_objects:
            if obj.name not in view_layer.objects: continue
            try:
                if obj.hide_get(): obj.hide_set(False)
            except Exception: pass
            if obj.hide_viewport: obj.hide_viewport = False
            for col in obj.users_collection:
                if col.hide_viewport: col.hide_viewport = False
            try: obj.select_set(True)
            except RuntimeError: continue
            selected_count += 1
            if not active_set:
                context.view_layer.objects.active = obj; active_set = True
        if selected_count == 0:
            self.report({'ERROR'}, "Tìm thấy object trùng tên nhưng không có object nào nằm trong View Layer hiện tại")
            return {'CANCELLED'}
        try: bpy.ops.outliner.show_active()
        except Exception: pass
        self.report({'INFO'}, f"[Theo Tên Trùng] Đã chọn {selected_count} object.")
        return {'FINISHED'}

class OBJECT_OT_atlat_swap_list_add(bpy.types.Operator):
    bl_idname = "object.atlat_swap_list_add"
    bl_label = "Thêm dòng nguồn Swap"
    bl_options = {'REGISTER', 'UNDO'}
    def execute(self, context):
        context.scene.atlat_swap_list.add()
        return {'FINISHED'}

class OBJECT_OT_atlat_swap_list_add_selected(bpy.types.Operator):
    bl_idname = "object.atlat_swap_list_add_selected"
    bl_label = "Thêm CI đang chọn vào danh sách Swap"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context):
        return any(is_collection_instance(o) for o in context.selected_objects)
    def execute(self, context):
        scene = context.scene
        added_new = 0; incremented = 0
        for obj in context.selected_objects:
            if not is_collection_instance(obj): continue
            existing_item = None
            for it in scene.atlat_swap_list:
                if it.obj == obj: existing_item = it; break
            if existing_item is not None:
                existing_item.count = min(99, existing_item.count + 1); incremented += 1
            else:
                item = scene.atlat_swap_list.add(); item.obj = obj; item.count = 1; added_new += 1
        if added_new == 0 and incremented == 0:
            self.report({'WARNING'}, "Không có Collection Instance nào trong vùng chọn")
            return {'CANCELLED'}
        self.report({'INFO'}, f"Đã thêm {added_new} dòng mới.")
        return {'FINISHED'}

class OBJECT_OT_atlat_swap_list_count_delta(bpy.types.Operator):
    bl_idname = "object.atlat_swap_list_count_delta"
    bl_label = "Tăng/giảm số lần lặp"
    bl_options = {'REGISTER', 'UNDO'}
    index: bpy.props.IntProperty()
    delta: bpy.props.IntProperty(default=1)
    def execute(self, context):
        swap_list = context.scene.atlat_swap_list
        if 0 <= self.index < len(swap_list):
            item = swap_list[self.index]
            item.count = max(1, min(99, item.count + self.delta))
        return {'FINISHED'}

class OBJECT_OT_atlat_swap_list_remove(bpy.types.Operator):
    bl_idname = "object.atlat_swap_list_remove"
    bl_label = "Xoá dòng nguồn Swap"
    bl_options = {'REGISTER', 'UNDO'}
    index: bpy.props.IntProperty()
    def execute(self, context):
        swap_list = context.scene.atlat_swap_list
        if 0 <= self.index < len(swap_list): swap_list.remove(self.index)
        return {'FINISHED'}

class OBJECT_OT_atlat_swap_instance_source(bpy.types.Operator):
    bl_idname = "object.atlat_swap_instance_source"
    bl_label = "Swap Instance Source"
    bl_description = "Đổi source cho các Collection Instance đang chọn."
    bl_options = {'REGISTER', 'UNDO'}

    @staticmethod
    def _resolve_source_from_object(obj):
        if obj is None: return None
        base = strip_dup_suffix(obj.name)
        for c in obj.users_collection:
            if strip_dup_suffix(c.name) == base: return c
        if len(obj.users_collection) == 1: return obj.users_collection[0]
        return None

    @classmethod
    def poll(cls, context):
        scene = context.scene
        use_active = getattr(scene, "atlat_swap_use_active_mode", False)
        swap_list = getattr(scene, "atlat_swap_list", None)
        has_list = swap_list is not None and any(it.obj is not None and is_collection_instance(it.obj) for it in swap_list)
        if use_active or not has_list:
            obj = context.active_object
            if obj is None: return False
            if is_collection_instance(obj):
                return any(is_collection_instance(o) and o != obj for o in context.selected_objects)
            if cls._resolve_source_from_object(obj) is None: return False
            return any(is_collection_instance(o) for o in context.selected_objects)
        return any(is_collection_instance(o) for o in context.selected_objects)

    def execute(self, context):
        scene = context.scene
        use_active = getattr(scene, "atlat_swap_use_active_mode", False)
        swap_list_raw = getattr(scene, "atlat_swap_list", [])
        swap_sources = []
        for it in swap_list_raw:
            if it.obj is None or not is_collection_instance(it.obj): continue
            cnt = max(1, min(99, getattr(it, "count", 1)))
            swap_sources.extend([it.obj.instance_collection] * cnt)
        if use_active or not swap_sources:
            active_obj = context.active_object
            if is_collection_instance(active_obj):
                new_source = active_obj.instance_collection
                if not new_source:
                    self.report({'ERROR'}, "Active object chưa có source collection")
                    return {'CANCELLED'}
                return self._execute_list_mode(context, [new_source], exclude_obj=active_obj)
            new_source = self._resolve_source_from_object(active_obj)
            if new_source is None:
                self.report({'ERROR'}, "Active phải là Collection Instance, hoặc là object nằm trong Collection Source")
                return {'CANCELLED'}
            return self._execute_list_mode(context, [new_source], exclude_obj=active_obj)
        return self._execute_list_mode(context, swap_sources)

    def _execute_list_mode(self, context, swap_sources, exclude_obj=None):
        scene = context.scene
        targets = [o for o in context.selected_objects if is_collection_instance(o) and o != exclude_obj]
        if not targets:
            self.report({'ERROR'}, "Không có Collection Instance nào trong vùng chọn để swap")
            return {'CANCELLED'}
        h_axis_full = scene.atlat_grid_horizontal_axis
        h_axis = h_axis_full[0]; h_sign = h_axis_full[1]
        fit_scale = getattr(scene, "atlat_swap_keep_scale", False)
        existing_names = set(o.name for o in bpy.data.objects)
        old_collections_to_check = set()
        created_objects = []
        processed_origin_count = 0; fit_scaled_count = 0
        name_idx_cache = {}
        def _next_free_name(base_name):
            idx = name_idx_cache.get(base_name, 1)
            while True:
                candidate = f"{base_name}.{idx:03d}"
                if candidate not in existing_names:
                    existing_names.add(candidate)
                    name_idx_cache[base_name] = idx + 1
                    return candidate
                idx += 1
        need_bbox = fit_scale or len(swap_sources) > 1
        for origin in targets:
            old_coll = origin.instance_collection
            if old_coll: old_collections_to_check.add(old_coll)
            ref_quat = safe_world_quat(origin) if need_bbox else None
            old_bbox = None
            if fit_scale:
                depsgraph_pre = context.evaluated_depsgraph_get()
                old_bbox = get_full_local_bbox(origin, depsgraph_pre, ref_quat)
            first_source = swap_sources[0]
            origin.instance_collection = first_source
            origin.name = _next_free_name(first_source.name)
            slots = [origin]
            for extra_source in swap_sources[1:]:
                new_obj = origin.copy()
                new_obj.instance_collection = extra_source
                for col in list(origin.users_collection): col.objects.link(new_obj)
                new_obj.name = _next_free_name(extra_source.name)
                slots.append(new_obj); created_objects.append(new_obj)
            bbox = {}; valid_slots = []
            if need_bbox:
                depsgraph = context.evaluated_depsgraph_get()
                for o in slots:
                    b = get_grid_bbox(o, depsgraph, h_axis, ref_quat)
                    if b is not None: bbox[o] = b
                valid_slots = [o for o in slots if o in bbox]
                if len(valid_slots) > 1:
                    def move_obj(o, dh=0.0, dz=0.0):
                        if h_axis == 'X': delta_local = Vector((dh, 0.0, dz))
                        else: delta_local = Vector((0.0, dh, dz))
                        delta_world = ref_quat.to_matrix() @ delta_local
                        mw = o.matrix_world.copy(); mw.translation += delta_world; o.matrix_world = mw
                        bbox[o]['minh'] += dh; bbox[o]['maxh'] += dh; bbox[o]['minz'] += dz; bbox[o]['maxz'] += dz
                    anchor = valid_slots[0]; target_minz = bbox[anchor]['minz']
                    for o in valid_slots[1:]:
                        dz = target_minz - bbox[o]['minz']
                        if abs(dz) > 1e-9: move_obj(o, dz=dz)
                    for k in range(1, len(valid_slots)):
                        prev_o = valid_slots[k - 1]; cur_o = valid_slots[k]
                        if h_sign == '-': dh = bbox[prev_o]['maxh'] - bbox[cur_o]['minh']
                        else: dh = bbox[prev_o]['minh'] - bbox[cur_o]['maxh']
                        if abs(dh) > 1e-9: move_obj(cur_o, dh=dh)
                if fit_scale and old_bbox is not None and valid_slots:
                    depsgraph_post = context.evaluated_depsgraph_get()
                    full_bboxes = [get_full_local_bbox(o, depsgraph_post, ref_quat) for o in valid_slots]
                    full_bboxes = [b for b in full_bboxes if b is not None]
                    if full_bboxes:
                        new_minx = min(b['minx'] for b in full_bboxes); new_maxx = max(b['maxx'] for b in full_bboxes)
                        new_miny = min(b['miny'] for b in full_bboxes); new_maxy = max(b['maxy'] for b in full_bboxes)
                        new_minz = min(b['minz'] for b in full_bboxes); new_maxz = max(b['maxz'] for b in full_bboxes)
                        new_x_size = new_maxx - new_minx; new_y_size = new_maxy - new_miny; new_z_size = new_maxz - new_minz
                        old_x_size = old_bbox['maxx'] - old_bbox['minx']; old_y_size = old_bbox['maxy'] - old_bbox['miny']; old_z_size = old_bbox['maxz'] - old_bbox['minz']
                        scale_x = (old_x_size / new_x_size) if new_x_size > 1e-9 else 1.0
                        scale_y = (old_y_size / new_y_size) if new_y_size > 1e-9 else 1.0
                        scale_z = (old_z_size / new_z_size) if new_z_size > 1e-9 else 1.0
                        if (abs(scale_x - 1.0) > 1e-6 or abs(scale_y - 1.0) > 1e-6 or abs(scale_z - 1.0) > 1e-6):
                            pivot = slots[0].matrix_world.translation.copy()
                            R3 = ref_quat.to_matrix(); R = R3.to_4x4(); R_inv = R.inverted()
                            S = Matrix.Diagonal((scale_x, scale_y, scale_z, 1.0))
                            T = Matrix.Translation(pivot); T_inv = Matrix.Translation(-pivot)
                            transform = T @ R @ S @ R_inv @ T_inv
                            for o in slots: o.matrix_world = transform @ o.matrix_world
                            fit_scaled_count += 1
            for o in slots:
                try: o.select_set(True)
                except RuntimeError: pass
            context.view_layer.objects.active = slots[-1]
            processed_origin_count += 1
        purged_count = 0
        if old_collections_to_check:
            used_collections = set()
            for o in bpy.data.objects:
                ic = o.instance_collection
                if ic is not None: used_collections.add(ic)
            for coll in old_collections_to_check:
                if coll not in used_collections:
                    bpy.data.collections.remove(coll); purged_count += 1
        self.report({'INFO'}, f"Đã swap {processed_origin_count} CI gốc bằng {len(swap_sources)} nguồn (tạo thêm {len(created_objects)} object mới).")
        return {'FINISHED'}

class OBJECT_OT_atlat_select_collection_instances(bpy.types.Operator):
    bl_idname = "object.atlat_select_collection_instances"
    bl_label = "Select Instances Only"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context): return len(context.selected_objects) > 0
    def execute(self, context):
        instances = [o for o in context.selected_objects if is_collection_instance(o)]
        if not instances:
            self.report({'WARNING'}, "Không có Collection Instance nào trong vùng chọn")
            return {'CANCELLED'}
        bpy.ops.object.select_all(action='DESELECT')
        for obj in instances: obj.select_set(True)
        context.view_layer.objects.active = instances[0]
        self.report({'INFO'}, f"Đã chọn {len(instances)} Collection Instance.")
        return {'FINISHED'}

class OBJECT_OT_atlat_select_instances_from_objects(bpy.types.Operator):
    bl_idname = "object.atlat_select_instances_from_objects"
    bl_label = "Select Instances from Objects"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context): return len(context.selected_objects) > 0
    def execute(self, context):
        source_collections = set()
        for obj in context.selected_objects:
            for coll in obj.users_collection: source_collections.add(coll)
        if not source_collections:
            self.report({'WARNING'}, "Các object đang chọn không nằm trong collection nào.")
            return {'CANCELLED'}
        found_instances = []
        for obj in context.scene.objects:
            if is_collection_instance(obj) and obj.instance_collection in source_collections: found_instances.append(obj)
        if not found_instances:
            self.report({'WARNING'}, "Không tìm thấy Collection Instance nào sử dụng các collection này.")
            return {'CANCELLED'}
        unhide_count = 0
        for inst in found_instances:
            if inst.hide_viewport: inst.hide_viewport = False; unhide_count += 1
            inst.select_set(True)
        if context.active_object not in found_instances: context.view_layer.objects.active = found_instances[0]
        self.report({'INFO'}, f"Đã chọn thêm {len(found_instances)} Collection Instance.")
        return {'FINISHED'}

# ---------------------------------------------------------------------------
# CREATE COLLECTION
# ---------------------------------------------------------------------------
def get_active_parent_collection(obj, context):
    view_layer = context.view_layer
    active_layer_coll = view_layer.active_layer_collection
    if active_layer_coll:
        if obj.name in active_layer_coll.collection.objects: return active_layer_coll.collection
        if obj.users_collection: return obj.users_collection[0]
    return context.scene.collection

class NTT_OT_create_collection_per_object(bpy.types.Operator):
    bl_idname = "ntt.create_collection_per_object"
    bl_label = "Create Collection Per Object"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context): return len(context.selected_objects) > 0
    def execute(self, context):
        selected_objects = context.selected_objects
        if not selected_objects:
            self.report({'WARNING'}, "No object selected")
            return {'CANCELLED'}
        for obj in selected_objects:
            parent_coll = get_active_parent_collection(obj, context)
            target_coll = parent_coll.children.get(obj.name)
            if not target_coll:
                target_coll = bpy.data.collections.new(obj.name)
                parent_coll.children.link(target_coll)
            for col in list(obj.users_collection): col.objects.unlink(obj)
            target_coll.objects.link(obj)
        self.report({'INFO'}, f"Đã tạo collection cho {len(selected_objects)} object.")
        return {'FINISHED'}

# ---------------------------------------------------------------------------
# SNAP INSTANCE
# ---------------------------------------------------------------------------
class NTT_OT_snap_instance(bpy.types.Operator):
    bl_idname = "ntt.snap_instance"
    bl_label = "Snap Instance"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context): return context.scene.ntt_snap_source_collection is not None and len(context.selected_objects) > 0
    def execute(self, context):
        scene = context.scene
        source_coll = scene.ntt_snap_source_collection
        targets = context.selected_objects
        keep_scale = getattr(scene, "atlat_swap_keep_scale", False)
        if not source_coll:
            self.report({'WARNING'}, "Chưa chọn collection nguồn")
            return {'CANCELLED'}
        if not targets:
            self.report({'WARNING'}, "Chưa chọn object đích")
            return {'CANCELLED'}
        count = 0; fit_scaled_count = 0
        for obj in targets:
            inst = bpy.data.objects.new(name=source_coll.name, object_data=None)
            inst.instance_type = 'COLLECTION'; inst.instance_collection = source_coll
            inst.matrix_world = obj.matrix_world.copy()
            context.scene.collection.objects.link(inst); count += 1
            if keep_scale:
                ref_quat = safe_world_quat(obj)
                depsgraph = context.evaluated_depsgraph_get()
                old_bbox = get_full_local_bbox(obj, depsgraph, ref_quat)
                new_bbox = get_full_local_bbox(inst, depsgraph, ref_quat)
                if old_bbox is not None and new_bbox is not None:
                    old_x = old_bbox['maxx'] - old_bbox['minx']; old_y = old_bbox['maxy'] - old_bbox['miny']; old_z = old_bbox['maxz'] - old_bbox['minz']
                    new_x = new_bbox['maxx'] - new_bbox['minx']; new_y = new_bbox['maxy'] - new_bbox['miny']; new_z = new_bbox['maxz'] - new_bbox['minz']
                    scale_x = (old_x / new_x) if new_x > 1e-9 else 1.0
                    scale_y = (old_y / new_y) if new_y > 1e-9 else 1.0
                    scale_z = (old_z / new_z) if new_z > 1e-9 else 1.0
                    if (abs(scale_x - 1.0) > 1e-6 or abs(scale_y - 1.0) > 1e-6 or abs(scale_z - 1.0) > 1e-6):
                        inst.scale = Vector((inst.scale.x * scale_x, inst.scale.y * scale_y, inst.scale.z * scale_z))
                        fit_scaled_count += 1
        self.report({'INFO'}, f"Đã tạo {count} instance từ '{source_coll.name}'.")
        return {'FINISHED'}

class NTT_OT_pick_source_from_selected(bpy.types.Operator):
    bl_idname = "ntt.pick_source_from_selected"
    bl_label = "Pick Collection From Active Object"
    bl_options = {'REGISTER', 'UNDO'}
    @classmethod
    def poll(cls, context): return context.active_object is not None
    def execute(self, context):
        scene = context.scene; obj = context.active_object
        if obj is None:
            self.report({'WARNING'}, "No active object")
            return {'CANCELLED'}
        colls = [c for c in obj.users_collection if c != scene.collection]
        if not colls:
            self.report({'WARNING'}, f"'{obj.name}' chỉ nằm trong Scene Collection root")
            return {'CANCELLED'}
        if len(colls) > 1:
            names = ", ".join(c.name for c in colls)
            self.report({'INFO'}, f"'{obj.name}' nằm trong nhiều collection ({names}) — dùng '{colls[0].name}'")
            scene.ntt_snap_source_collection = colls[0]
            return {'FINISHED'}
        scene.ntt_snap_source_collection = colls[0]
        return {'FINISHED'}

# ----------------------------------------------------------------------------- Instance Tools
@_sub_panel("ATLAT_PT_instance", "Instance Tools", "ATLAT_PT_main", 'OUTLINER_COLLECTION')
def _ui_instance(layout, context):
    pass

@_sub_panel("ATLAT_PT_create_collection", "Create Collection", "ATLAT_PT_instance", 'GROUP')
def _ui_create_collection(layout, context):
    layout.operator("ntt.create_collection_per_object", icon='GROUP', text="Tạo Collection cho mỗi Object")

@_sub_panel("ATLAT_PT_snap_instance", "Snap Instance", "ATLAT_PT_instance", 'SNAP_ON')
def _ui_snap_instance(layout, context):
    scene = context.scene
    row = layout.row(align=True)
    row.prop(scene, "ntt_snap_source_collection", text="Source")
    row.operator("ntt.pick_source_from_selected", text="", icon='EYEDROPPER')
    layout.prop(scene, "atlat_swap_keep_scale")
    layout.operator("ntt.snap_instance", icon='OUTLINER_COLLECTION', text="Snap Instance vào Object đã chọn")

@_sub_panel("ATLAT_PT_instance_tools", "Instance Tools", "ATLAT_PT_instance", 'LINKED')
def _ui_instance_tools(layout, context):
    scene = context.scene
    layout.operator("object.atlat_select_collection_instances", icon='RESTRICT_SELECT_OFF', text="Lọc Instance từ vùng chọn")
    layout.operator("object.atlat_select_instances_from_objects", icon='LINKED', text="Chọn Instance từ Object (Reverse Drill)")
    layout.operator("object.atlat_drill_into_instance", icon='OUTLINER_DATA_MESH', text="Drill Into Instance")
    use_active_mode = scene.atlat_swap_use_active_mode
    toggle_row = layout.row(align=True)
    toggle_row.prop(scene, "atlat_swap_use_active_mode")
    toggle_row.prop(scene, "atlat_swap_keep_scale")
    swap_box = layout.box()
    swap_box.enabled = not use_active_mode
    swap_header = swap_box.row(align=True)
    swap_header.label(text="Danh sách nguồn Swap (tuỳ chọn):", icon='PRESET')
    swap_header.operator("object.atlat_swap_list_add_selected", text="", icon='RESTRICT_SELECT_OFF')
    swap_header.operator("object.atlat_swap_list_add", text="", icon='ADD')
    if len(scene.atlat_swap_list) == 0:
        swap_box.label(text="Trống → Swap dùng Active làm nguồn (cơ chế cũ)", icon='INFO')
    else:
        for i, item in enumerate(scene.atlat_swap_list):
            row = swap_box.row(align=True)
            row.prop(item, "obj", text="")
            count_holder = row.row(align=True)
            count_holder.ui_units_x = 2.2
            count_holder.prop(item, "count", text="")
            op_dec = row.operator("object.atlat_swap_list_count_delta", text="", icon='TRIA_DOWN')
            op_dec.index = i; op_dec.delta = -1
            op_inc = row.operator("object.atlat_swap_list_count_delta", text="", icon='TRIA_UP')
            op_inc.index = i; op_inc.delta = 1
            op_rm = row.operator("object.atlat_swap_list_remove", text="", icon='X')
            op_rm.index = i
    layout.operator("object.atlat_swap_instance_source", icon='FILE_REFRESH', text="Swap Source")

@_sub_panel("ATLAT_PT_align_grid", "Ghép Sát Lưới", "ATLAT_PT_instance", 'SNAP_FACE')
def _ui_align_grid(layout, context):
    scene = context.scene
    col = layout.column(align=True)
    col.label(text="Hỗ trợ Collection Instance", icon='OUTLINER_COLLECTION')
    col.prop(scene, "atlat_grid_use_global", text="Global", toggle=True)
    col.prop(scene, "atlat_grid_horizontal_axis", text="Trục ngang")
    col.prop(scene, "atlat_row_tolerance", text="Ngưỡng gom hàng (Z)")
    col.operator("object.atlat_align_grid", icon='SNAP_FACE')

@_sub_panel("ATLAT_PT_align_location", "Align Location", "ATLAT_PT_instance", 'ORIENTATION_CURSOR')
def _ui_align_location(layout, context):
    scene = context.scene
    row_axis = layout.row(align=True)
    row_axis.prop(scene, "atlat_align_x", toggle=True)
    row_axis.prop(scene, "atlat_align_y", toggle=True)
    row_axis.prop(scene, "atlat_align_z", toggle=True)
    layout.prop(scene, "atlat_align_use_global", toggle=True,
                icon="ORIENTATION_GLOBAL" if scene.atlat_align_use_global else "ORIENTATION_LOCAL")
    layout.operator("object.atlat_align_location", icon='OBJECT_ORIGIN')

@_sub_panel("ATLAT_PT_cn_moved", "Collection Nguồn bị move", "ATLAT_PT_instance", 'FILE_REFRESH')
def _ui_cn_moved(layout, context):
    scene = context.scene
    cn_row = layout.row(align=True)
    cn_row.prop(scene, "atlat_cn_live_update", toggle=True, icon='PLAY' if scene.atlat_cn_live_update else 'PAUSE')
    bake_sub = cn_row.row(align=True)
    bake_sub.enabled = not scene.atlat_cn_live_update
    bake_sub.operator("object.atlat_cn_bake", text="Bake", icon='FILE_REFRESH')
    cn_row2 = layout.row(align=True)
    cn_row2.operator("object.atlat_cn_set_anchor", text="Set Anchor", icon='PINNED')
    cn_row2.operator("object.atlat_cn_zero_offset", text="Zero Offset", icon='LOOP_BACK')


# ---------------------------------------------------------------------------
# ĐĂNG KÝ (gọi từ __init__.py)
# ---------------------------------------------------------------------------
PROPERTY_GROUPS = (
    ATLAT_SwapListItem,
)
CLASSES = (
    OBJECT_OT_atlat_cn_set_anchor,
    OBJECT_OT_atlat_cn_zero_offset,
    OBJECT_OT_atlat_cn_bake,
    OBJECT_OT_atlat_align_grid,
    OBJECT_OT_atlat_align_location,
    OBJECT_OT_atlat_drill_into_instance,
    OBJECT_OT_atlat_swap_list_add,
    OBJECT_OT_atlat_swap_list_add_selected,
    OBJECT_OT_atlat_swap_list_count_delta,
    OBJECT_OT_atlat_swap_list_remove,
    OBJECT_OT_atlat_swap_instance_source,
    OBJECT_OT_atlat_select_collection_instances,
    OBJECT_OT_atlat_select_instances_from_objects,
    NTT_OT_create_collection_per_object,
    NTT_OT_snap_instance,
    NTT_OT_pick_source_from_selected,
)


def register_properties():
    bpy.types.Scene.atlat_swap_list = bpy.props.CollectionProperty(type=ATLAT_SwapListItem, name="Danh sách nguồn Swap")
    bpy.types.Scene.atlat_swap_use_active_mode = bpy.props.BoolProperty(name="Dùng Active", default=False)
    bpy.types.Scene.atlat_swap_keep_scale = bpy.props.BoolProperty(name="Keep Scale", default=False)
    bpy.types.Scene.atlat_row_tolerance = bpy.props.FloatProperty(name="Ngưỡng gom hàng", default=0.05, min=0.0, precision=4)
    bpy.types.Scene.atlat_grid_horizontal_axis = bpy.props.EnumProperty(name="Trục ngang", items=[('X-', "X-", " "), ('X+', "X+", " "), ('Y-', "Y-", " "), ('Y+', "Y+", " ")], default='Y-')
    bpy.types.Scene.atlat_grid_use_global = bpy.props.BoolProperty(name="Global", default=True)
    bpy.types.Scene.atlat_align_x = bpy.props.BoolProperty(name="X", default=True)
    bpy.types.Scene.atlat_align_y = bpy.props.BoolProperty(name="Y", default=True)
    bpy.types.Scene.atlat_align_z = bpy.props.BoolProperty(name="Z", default=False)
    bpy.types.Scene.atlat_align_use_global = bpy.props.BoolProperty(name="Global", default=True)
    bpy.types.Scene.ntt_snap_source_collection = bpy.props.PointerProperty(name="Source Collection", type=bpy.types.Collection)
    bpy.types.Scene.atlat_cn_live_update = bpy.props.BoolProperty(name="Live", default=False, update=_atlat_cn_live_update_toggled)


def unregister_properties():
    for name in ('atlat_swap_list', 'atlat_swap_use_active_mode', 'atlat_swap_keep_scale', 'atlat_row_tolerance', 'atlat_grid_horizontal_axis', 'atlat_grid_use_global', 'atlat_align_x', 'atlat_align_y', 'atlat_align_z', 'atlat_align_use_global', 'ntt_snap_source_collection', 'atlat_cn_live_update'):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)


def register_handlers():
    if atlat_cn_on_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(atlat_cn_on_load_post)
    try:
        scene = bpy.context.scene
        if scene is not None and getattr(scene, "atlat_cn_live_update", False):
            for coll in atlat_cn_get_tracked_collections():
                if coll.get(_ATLAT_CN_ANCHOR_KEY, None) is None:
                    atlat_cn_set_anchor(coll)
            if atlat_cn_live_handler not in bpy.app.handlers.depsgraph_update_post:
                bpy.app.handlers.depsgraph_update_post.append(atlat_cn_live_handler)
    except Exception:
        pass


def unregister_handlers():
    if atlat_cn_live_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(atlat_cn_live_handler)
    if atlat_cn_on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(atlat_cn_on_load_post)
