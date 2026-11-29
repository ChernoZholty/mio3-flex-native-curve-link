bl_info = {
    "name": "Mio3 Flex - Curve Mesh Lab",
    "author": "ChernoZholty",
    "version": (0, 4, 1),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > Mio3",
    "description": "Experimental mesh-first curve controllers for Mio3 Flex Path Deform",
    "category": "Mesh",
}

import bpy
from bpy.props import BoolProperty, PointerProperty
from . import core, updater


class MIO3S_PT_CurveMeshLab(bpy.types.Panel):
    bl_label = "Mio3 Flex - Curve Mesh Lab"
    bl_idname = "MIO3S_PT_curve_mesh_lab"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Mio3'

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and (
            obj.type == 'MESH' or (obj.type == 'CURVE' and obj.get(core.CONTROLLER_TAG, False))
        )

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        layout.label(text="Экспериментальная mesh-first система", icon='EXPERIMENTAL')
        layout.label(text="Mesh остаётся обычным Mesh-объектом.")
        if obj.type == 'MESH':
            controllers = core.controllers_for_target(obj)
            layout.label(text=f"Связанных контроллеров: {len(controllers)}")
            if controllers:
                layout.operator("object.mio3s_select_controller", icon='CURVE_DATA')
            else:
                layout.label(text="Сначала подтверди Path Deform в Mio3 Flex.")
        else:
            paths = core._controller_paths(obj)
            layout.label(text=f"Независимых кривых-контроллеров: {len(paths)}")
            layout.label(text="L — выделить кривую Mio3 Flex под курсором")
            layout.label(text="Shift+L — добавить вторую кривую-контроллер")
            layout.label(text="Ctrl+Click — shortest path внутри кривой")
            layout.label(text="G / R / S — обычные трансформации точек")
            layout.label(text="Alt+S — Roundness через радиус точки")
            layout.separator()
            layout.label(text="Две целые кривые: общий редактируемый master.")
            layout.label(text="Alt+A или Shift+L на master: вернуть независимые кривые.")
            layout.label(text="Tab: временно выйти из Edit Mode; master сохранится.")
            layout.operator("object.mio3s_sync_controller", icon='FILE_REFRESH')
            layout.operator("object.mio3s_edit_target_mesh", icon='OUTLINER_OB_MESH')
            layout.operator("object.mio3s_remove_controller", icon='UNLINKED')

        layout.separator()
        box = layout.box()
        box.label(text="Обновление аддона", icon='IMPORT')
        box.operator("mio3s.check_updates", text="Обновить", icon='FILE_REFRESH')
        status_getter = getattr(updater, "get_status", None)
        if callable(status_getter):
            try:
                status_text = str(status_getter())
            except Exception as exc:
                status_text = f"Статус обновлений недоступен: {exc}"
        else:
            status_text = str(
                getattr(updater, "_STATUS", "Модуль обновления ещё не предоставляет статус")
            )
        box.label(text=status_text)


_CLASSES = (MIO3S_PT_CurveMeshLab,)


def register():
    addon_info = globals().get("bl_info")
    addon_version = addon_info.get("version", (0, 4, 0)) if isinstance(addon_info, dict) else (0, 4, 0)
    print(f"[Mio3 Flex Curve Mesh Lab] Register: Blender={bpy.app.version_string}, add-on={addon_version}")
    updater.register()
    core.register_classes()
    bpy.types.Object.mio3s_target = PointerProperty(
        name="Target Mesh",
        description="Mesh controlled by this Mio3 Flex Curve controller",
        type=bpy.types.Object,
    )
    bpy.types.Object.mio3s_live_link = BoolProperty(
        name="Live Link",
        description="Update the target mesh while this controller is edited",
        get=core.get_live_link,
        set=core.set_live_link,
    )
    bpy.types.WindowManager.mio3s_auto_create_controller = BoolProperty(
        name="Auto-create controller after Path Deform",
        description="Create independent curve controllers whenever Mio3 Flex Path Deform is confirmed",
        default=True,
    )
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    core.register_handlers()


def unregister():
    core.unregister_handlers()
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    core.unregister_classes()
    if hasattr(bpy.types.Object, "mio3s_live_link"):
        del bpy.types.Object.mio3s_live_link
    if hasattr(bpy.types.Object, "mio3s_target"):
        del bpy.types.Object.mio3s_target
    if hasattr(bpy.types.WindowManager, "mio3s_auto_create_controller"):
        del bpy.types.WindowManager.mio3s_auto_create_controller
    updater.unregister()


if __name__ == "__main__":
    register()
