"""Lightweight GitHub updater for Mio3 Flex - Curve Mesh Lab.

The updater checks a public JSON manifest and installs a hash-verified ZIP
package into the currently installed Blender extension directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import bpy
from bpy.props import BoolProperty


REPOSITORY = "ChernoZholty/mio3-flex-native-curve-link"
BRANCH = "main"
UPDATE_MANIFEST_URL = (
    f"https://raw.githubusercontent.com/{REPOSITORY}/{BRANCH}/update.json"
)
USER_AGENT = "Mio3FlexCurveMeshLab-Updater/1"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_FILES_BYTES = 8 * 1024 * 1024

_STATUS = "Обновления ещё не проверялись"
_RESULT = None
_RESULT_LOCK = threading.Lock()
_WORKER = None
_STOP = threading.Event()


def _local_version():
    package = sys.modules.get(__package__)
    addon_info = getattr(package, "bl_info", None) if package is not None else None
    if isinstance(addon_info, dict):
        try:
            return tuple(int(part) for part in addon_info.get("version", (0, 0, 0)))
        except (TypeError, ValueError):
            pass

    # Blender extension imports may not expose legacy bl_info metadata in
    # every load path. The manifest is the authoritative local version.
    try:
        manifest_path = Path(__file__).resolve().with_name("blender_manifest.toml")
        manifest_text = manifest_path.read_text(encoding="utf-8")
        for line in manifest_text.splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == "version":
                return _parse_version(value.strip().strip('"').strip("'"))
    except (OSError, ValueError, TypeError):
        pass
    return (0, 3, 10)


def _parse_version(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d+\.\d+\.\d+", value):
        raise ValueError("Некорректный номер версии в update.json")
    return tuple(int(part) for part in value.split("."))


def _read_url(url, limit):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Скачиваемый файл превышает допустимый размер")
    return data


def _worker_check_and_download():
    global _RESULT
    try:
        manifest_bytes = _read_url(UPDATE_MANIFEST_URL, MAX_MANIFEST_BYTES)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        remote_version_text = manifest.get("version")
        remote_version = _parse_version(remote_version_text)
        local_version = _local_version()

        if remote_version <= local_version:
            result = {
                "status": "up_to_date",
                "version": remote_version_text,
            }
        else:
            file_entries = manifest.get("files")
            if not isinstance(file_entries, list) or not file_entries:
                raise ValueError("В update.json отсутствует список файлов")

            downloaded_files = {}
            chunk_groups = {}
            total_size = 0
            for entry in file_entries:
                if not isinstance(entry, dict):
                    raise ValueError("Некорректная запись файла обновления")
                relative_path = entry.get("path")
                target_name = entry.get("target", relative_path)
                expected_hash = str(entry.get("sha256", "")).lower()
                if (
                    not isinstance(relative_path, str)
                    or not relative_path
                    or "/" in relative_path
                    or "\\" in relative_path
                    or relative_path in (".", "..")
                    or not isinstance(target_name, str)
                    or not target_name
                    or "/" in target_name
                    or "\\" in target_name
                    or target_name in (".", "..")
                ):
                    raise ValueError("Недопустимый путь файла обновления")
                if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
                    raise ValueError(f"Некорректная SHA-256 для {relative_path}")

                file_url = (
                    f"https://raw.githubusercontent.com/{REPOSITORY}/"
                    f"{BRANCH}/mio3_flex_spline/{relative_path}"
                )
                file_bytes = _read_url(file_url, MAX_FILE_BYTES)
                if hashlib.sha256(file_bytes).hexdigest() != expected_hash:
                    raise ValueError(f"SHA-256 не совпадает для {relative_path}")
                total_size += len(file_bytes)
                if total_size > MAX_TOTAL_FILES_BYTES:
                    raise ValueError("Обновление превышает допустимый размер")

                part_number = entry.get("part")
                if part_number is None:
                    if target_name in downloaded_files or target_name in chunk_groups:
                        raise ValueError(f"Повторяющийся целевой файл {target_name}")
                    downloaded_files[target_name] = file_bytes
                else:
                    if not isinstance(part_number, int) or part_number < 1:
                        raise ValueError(f"Некорректный номер части {relative_path}")
                    chunk_groups.setdefault(target_name, []).append((part_number, file_bytes))

            for target_name, parts in chunk_groups.items():
                if target_name in downloaded_files:
                    raise ValueError(f"Целевой файл задан дважды: {target_name}")
                parts.sort(key=lambda item: item[0])
                indexes = [item[0] for item in parts]
                if indexes != list(range(1, len(parts) + 1)):
                    raise ValueError(f"В частях файла {target_name} есть пропуск")
                downloaded_files[target_name] = b"".join(item[1] for item in parts)

            result = {
                "status": "update_available",
                "version": remote_version_text,
                "files": downloaded_files,
            }
    except Exception as exc:
        result = {"status": "error", "message": str(exc)}

    _RESULT = result


def _install_files(files):
    package_dir = Path(__file__).resolve().parent
    package_name = package_dir.name
    parent_dir = package_dir.parent
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{package_name}_staging_", dir=str(parent_dir))
    )
    staged_package = staging_root / package_name
    backup_dir = parent_dir / f".{package_name}_backup"

    try:
        staged_package.mkdir(parents=True, exist_ok=True)
        for relative_path, file_bytes in files.items():
            relative = Path(relative_path)
            if (
                relative.is_absolute()
                or len(relative.parts) != 1
                or relative.name in (".", "..")
            ):
                raise ValueError("Обновление содержит недопустимый путь")
            (staged_package / relative.name).write_bytes(file_bytes)

        required_files = (
            staged_package / "__init__.py",
            staged_package / "core.py",
            staged_package / "updater.py",
            staged_package / "blender_manifest.toml",
        )
        if not all(path.is_file() for path in required_files):
            raise ValueError("В обновлении отсутствуют обязательные файлы аддона")

        manifest_text = (staged_package / "blender_manifest.toml").read_text(
            encoding="utf-8"
        )
        if f'id = "{package_name}"' not in manifest_text:
            raise ValueError("ID расширения в обновлении не совпадает с установленным")

        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.replace(package_dir, backup_dir)
        try:
            os.replace(staged_package, package_dir)
        except Exception:
            os.replace(backup_dir, package_dir)
            raise
        else:
            shutil.rmtree(backup_dir, ignore_errors=True)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

def _poll_result():
    global _RESULT, _WORKER, _STATUS
    with _RESULT_LOCK:
        result = _RESULT
        _RESULT = None

    if result is None:
        if _WORKER is not None and _WORKER.is_alive():
            return 0.25
        _WORKER = None
        return None

    _WORKER = None
    state = result.get("status")
    if state == "up_to_date":
        _STATUS = f"Установлена последняя версия ({result['version']})"
    elif state == "update_available":
        version = result["version"]
        try:
            _install_files(result["files"])
            _STATUS = f"Обновление до {version} установлено. Перезапусти Blender."
        except Exception as exc:
            _STATUS = f"Не удалось установить обновление: {exc}"
    else:
        _STATUS = f"Ошибка проверки обновлений: {result.get('message', 'неизвестная ошибка')}"
    return None


def start_update_check():
    global _STATUS, _WORKER, _RESULT
    if _WORKER is not None and _WORKER.is_alive():
        _STATUS = "Проверка обновлений уже выполняется…"
        return

    with _RESULT_LOCK:
        _RESULT = None
    _STATUS = "Проверяю GitHub…"
    _WORKER = threading.Thread(
        target=_worker_check_and_download,
        name="Mio3FlexUpdater",
        daemon=True,
    )
    _WORKER.start()
    if not bpy.app.timers.is_registered(_poll_result):
        bpy.app.timers.register(_poll_result, first_interval=0.25)


class MIO3S_AddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    auto_update: BoolProperty(
        name="Автоматически устанавливать обновления",
        description=(
            "Проверять GitHub при запуске Blender и автоматически устанавливать "
            "новую версию аддона"
        ),
        default=True,
    )

    def draw(self, context):
        self.layout.prop(self, "auto_update")
        self.layout.label(text="Источник: GitHub / " + REPOSITORY)


class MIO3S_OT_CheckUpdates(bpy.types.Operator):
    bl_idname = "mio3s.check_updates"
    bl_label = "Проверить обновления"
    bl_description = "Проверить GitHub и установить новую версию аддона, если она доступна"

    def execute(self, context):
        start_update_check()
        self.report({"INFO"}, "Проверка обновлений запущена")
        return {"FINISHED"}


_CLASSES = (MIO3S_AddonPreferences, MIO3S_OT_CheckUpdates)


def draw_update_ui(layout, context):
    box = layout.box()
    box.label(text="Обновления", icon="IMPORT")
    addon = context.preferences.addons.get(__package__)
    if addon is not None:
        box.prop(addon.preferences, "auto_update", text="Автообновление")
    box.operator("mio3s.check_updates", text="Проверить сейчас", icon="FILE_REFRESH")
    box.label(text=_STATUS)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)

    def startup_check():
        addon = bpy.context.preferences.addons.get(__package__)
        if addon is not None and addon.preferences.auto_update:
            start_update_check()
        return None

    bpy.app.timers.register(startup_check, first_interval=4.0)


def unregister():
    _STOP.set()
    if bpy.app.timers.is_registered(_poll_result):
        bpy.app.timers.unregister(_poll_result)
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
# --- 0.3.4 hot updater: apply updates without restarting Blender ---
import importlib
import sys
import traceback

_STARTUP_CHECK_TIMER = None


def _hot_reload_installed_addon():
    """Reload package modules in-place on Blender's main thread."""
    global _STATUS
    package = sys.modules.get(__package__)
    if package is None:
        _STATUS = "Файлы обновлены, пакет не найден для горячей перезагрузки."
        return None
    core_module = sys.modules.get(__package__ + ".core")
    updater_module = sys.modules.get(__package__ + ".updater")
    try:
        package.unregister()
        importlib.invalidate_caches()
        if core_module is not None:
            importlib.reload(core_module)
        if updater_module is not None:
            importlib.reload(updater_module)
        importlib.reload(package)
        package.register()
        print("[Mio3 Flex Curve Mesh Lab] Hot update applied without restarting Blender.")
    except Exception as exc:
        _STATUS = f"Файлы обновлены, но горячая перезагрузка не удалась: {exc}"
        traceback.print_exc()
        try:
            package.register()
        except Exception:
            traceback.print_exc()
    return None


def _poll_result():
    global _RESULT, _WORKER, _STATUS
    with _RESULT_LOCK:
        result = _RESULT
        _RESULT = None
    if result is None:
        if _WORKER is not None and _WORKER.is_alive():
            return 0.25
        _WORKER = None
        return None
    _WORKER = None
    state = result.get("status")
    if state == "up_to_date":
        _STATUS = f"Установлена последняя версия ({result['version']})"
    elif state == "update_available":
        version = result["version"]
        try:
            _install_files(result["files"])
            _STATUS = f"Обновление до {version} установлено. Применяю без перезапуска…"
            if not bpy.app.timers.is_registered(_hot_reload_installed_addon):
                bpy.app.timers.register(_hot_reload_installed_addon, first_interval=0.25)
        except Exception as exc:
            _STATUS = f"Не удалось установить обновление: {exc}"
            traceback.print_exc()
    else:
        _STATUS = f"Ошибка проверки обновлений: {result.get('message', 'неизвестная ошибка')}"
    return None


def _draw_update_preferences(self, context):
    layout = self.layout
    layout.prop(self, "auto_update")
    layout.operator("mio3s.check_updates", text="Проверить обновления сейчас", icon="FILE_REFRESH")
    layout.label(text=_STATUS)
    layout.label(text="Источник: GitHub / " + REPOSITORY)


# The update area is deliberately absent from the View3D N-panel.
def draw_update_ui(layout, context):
    return None


MIO3S_AddonPreferences.draw = _draw_update_preferences


def _startup_check():
    addon = bpy.context.preferences.addons.get(__package__)
    if addon is not None and addon.preferences.auto_update:
        start_update_check()
    return None


def register():
    global _STARTUP_CHECK_TIMER
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    if not bpy.app.timers.is_registered(_startup_check):
        bpy.app.timers.register(_startup_check, first_interval=4.0)
    _STARTUP_CHECK_TIMER = _startup_check


def unregister():
    for timer in (_poll_result, _hot_reload_installed_addon, _startup_check):
        try:
            if bpy.app.timers.is_registered(timer):
                bpy.app.timers.unregister(timer)
        except (ValueError, RuntimeError):
            pass
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass


def get_status():
    """Status text used by the add-on's View3D panel."""
    return _STATUS
