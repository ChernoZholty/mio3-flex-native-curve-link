bl_info = {
    "name": "Mio3 Flex - Native Curve Link",
    "author": "OpenAI",
    "version": (0, 3, 14),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > Mio3",
    "description": "Independent Edge Loop Curve controls with event-driven live sync and Undo/Redo recovery",
    "category": "Mesh",
}

import bpy
import traceback
from bpy.props import BoolProperty, PointerProperty
from . import core, updater


class MIO3S_PT_NativeCurveLink(bpy.types.Panel):
    bl_label = "Mio3 Flex - Native Curve Link"
    bl_idname = "MIO3S_PT_native_curve_link"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Mio3'

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is None:
            return False
        if obj.type == 'MESH':
            return obj.mode == 'EDIT' or bool(core.controllers_for_target(obj))
        return obj.type == 'CURVE' and obj.get(core.CONTROLLER_TAG, False)

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        if obj.type == 'MESH':
            layout.label(text="Path Deform сначала создаёт сплайн Mio3 Flex.")
            layout.prop(context.window_manager, "mio3s_auto_create_controller", text="Create Native Curve on Confirm")
            layout.label(text="После подтверждения Path Deform Curve откроется в Edit Mode.")
            layout.label(text="Mesh обновляется, пока Curve редактируется.")
            linked = core.controllers_for_target(obj)
            if linked:
                layout.separator()
                layout.label(text=f"Связанные Curve: {len(linked)}")
                layout.operator(
                    "object.mio3s_select_curve_controller",
                    text="Выбрать контроллеры в 3D View",
                    icon='CURVE_DATA',
                )
                layout.operator(
                    "object.mio3s_detach_curve_link",
                    text="Удалить связь с Curve",
                    icon='UNLINKED',
                )
            return

        spline_type = obj.data.splines[0].type if obj.data.splines else "NONE"
        if spline_type == 'BEZIER':
            layout.label(text="Bezier Controller", icon='CURVE_DATA')
        else:
            layout.label(text=f"Тип сплайна: {spline_type} (ожидается Bezier)", icon='ERROR')
        layout.prop(obj, "mio3s_live_link", text="Live Link")
        row = layout.row(align=True)
        row.operator("object.mio3s_sync_controller", icon='FILE_REFRESH')
        row.operator("object.mio3s_edit_target_mesh", icon='OUTLINER_OB_MESH', text="Edit Mesh")
        layout.operator("object.mio3s_remove_controller", icon='UNLINKED')
        layout.separator()
        layout.label(text="G: перемещение контрольных точек и handles")
        layout.label(text="S: Roundness 0..1, где 0 — острый угол")
        layout.label(text="Каждая отображаемая кривая Mio3 Flex имеет отдельный Curve-объект.")
        layout.label(text="Линия контроллера скрыта; видна только линия Mio3 Flex.")
        layout.label(text="Live Link не перезаписывает координаты handles.")
        layout.separator()
        layout.operator(
            "object.mio3s_detach_curve_link",
            text="Отключить связь (оставить Curve)",
            icon='UNLINKED',
        )
        layout.operator(
            "object.mio3s_remove_controller",
            text="Удалить контроллер",
            icon='TRASH',
        )


_CLASSES = (MIO3S_PT_NativeCurveLink,)


def register():
    addon_info = globals().get("bl_info")
    addon_version = (
        addon_info.get("version", (0, 3, 14))
        if isinstance(addon_info, dict)
        else (0, 3, 14)
    )
    print(
        "[Mio3 Flex Native Curve Link] DIAG: register() started; "
        f"Blender={bpy.app.version_string}, add-on={addon_version}"
    )
    updater.register()
    print("[Mio3 Flex Native Curve Link] DIAG: updater registered")
    core.register_classes()
    print("[Mio3 Flex Native Curve Link] DIAG: core classes registered")
    bpy.types.Object.mio3s_target = PointerProperty(type=bpy.types.Object)
    bpy.types.Object.mio3s_live_link = BoolProperty(
        name="Live Link",
        description="Update the target Mesh while this controller Curve is in Edit Mode",
        get=core.get_live_link,
        set=core.set_live_link,
    )
    bpy.types.WindowManager.mio3s_auto_create_controller = BoolProperty(
        name="Create Native Curve on Confirm",
        description="After confirming Mio3 Flex Path Deform, create a native Curve with the same control points",
        default=True,
    )
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    print("[Mio3 Flex Native Curve Link] DIAG: N-panel registered; calling core.register_handlers()")
    try:
        core.register_handlers()
    except Exception as exc:
        print(
            "[Mio3 Flex Native Curve Link] DIAG: core.register_handlers() raised "
            f"{type(exc).__name__}: {exc}"
        )
        traceback.print_exc()
    print("[Mio3 Flex Native Curve Link] DIAG: register() completed")


def unregister():
    updater.unregister()
    core.unregister_handlers()
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    if hasattr(bpy.types.WindowManager, "mio3s_auto_create_controller"):
        del bpy.types.WindowManager.mio3s_auto_create_controller
    if hasattr(bpy.types.Object, "mio3s_live_link"):
        del bpy.types.Object.mio3s_live_link
    if hasattr(bpy.types.Object, "mio3s_target"):
        del bpy.types.Object.mio3s_target
    core.unregister_classes()


if __name__ == "__main__":
    register()
