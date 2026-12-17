#!/usr/bin/env python3
"""
Скрипт автоматической синхронизации Xcode проекта (LLMFarm.xcodeproj/project.pbxproj):
1. Проверяет синтаксис файлов локализации (.strings) и конвертирует их в UTF-8.
2. Удаляет из PBXResourcesBuildPhase ссылки на любые отсутствующие .json и .gguf файлы,
   удалённую папку model_setting_templates (как PBXGroup, так и PBXFileReference) и дубликаты ресурсов.
3. Регистрирует все новые .swift файлы из LLMFarm/ и локализации Localizable.strings.
"""

import glob
import json
import os
import subprocess
import uuid


def gen_xcode_id() -> str:
    """Генерирует 24-символьный шестнадцатеричный идентификатор формата Xcode PBX."""
    return uuid.uuid4().hex[:24].upper()


def sanitize_and_validate_strings() -> None:
    """Проверяет кодировку и синтаксис всех .strings файлов локализации."""
    strings_files = glob.glob("LLMFarm/**/*.strings", recursive=True)
    for path in strings_files:
        with open(path, "rb") as f:
            raw = f.read()

        if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
            text = raw.decode("utf-16")
        elif raw.startswith(b"\xef\xbb\xbf"):
            text = raw[3:].decode("utf-8")
        else:
            text = raw.decode("utf-8")

        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)

        subprocess.check_call(["plutil", "-lint", path])
        print(f"[Localization] Проверен синтаксис: {path}")


def resource_exists_on_disk(fref_obj: dict, disk_names: set) -> bool:
    """Проверяет, существует ли ресурс где-либо в проекте на диске."""
    raw_path = fref_obj.get("path", "")
    raw_name = fref_obj.get("name") or os.path.basename(raw_path)

    if raw_path and os.path.exists(raw_path):
        return True
    if raw_path and os.path.exists(os.path.join("LLMFarm", raw_path)):
        return True
    if raw_name and raw_name in disk_names:
        return True
    return False


def json_resource_exists_on_disk(fref_obj: dict, disk_json_names: set) -> bool:
    """Проверяет, существует ли .json ресурс где-либо в проекте на диске."""
    return resource_exists_on_disk(fref_obj, disk_json_names)


def prune_missing_and_duplicate_resources(objects: dict) -> None:
    """
    Удаляет из JSON-структуры project.pbxproj ссылки на любые отсутствующие .json и .gguf файлы,
    удалённую папку model_setting_templates (PBXGroup и PBXFileReference) и дубликаты в PBXResourcesBuildPhase.
    """
    templates_dir = os.path.join("LLMFarm", "model_setting_templates")

    disk_json_names = set()
    disk_gguf_names = set()
    for pattern, target_set in (("**/*.json", disk_json_names), ("**/*.gguf", disk_gguf_names)):
        for path in glob.glob(pattern, recursive=True):
            if "/build/" in path or path.startswith("build/") or ".xcodeproj" in path or ".xcframework" in path:
                continue
            target_set.add(os.path.basename(path))

    dead_file_refs = set()
    dead_group_ids = set()

    # 1. Находим PBXFileReference и PBXGroup на отсутствующие .json/.gguf файлы и папку model_setting_templates
    for obj_id, obj in list(objects.items()):
        isa = obj.get("isa")
        path = obj.get("path", "")
        name = obj.get("name") or os.path.basename(path)

        if isa == "PBXFileReference":
            if (name == "model_setting_templates" or "model_setting_templates" in path) and not os.path.isdir(templates_dir):
                dead_file_refs.add(obj_id)
                print(f"[Cleanup] Удалён отсутствующий Folder PBXFileReference: {name} ({obj_id})")
            elif name.endswith(".json") or path.endswith(".json"):
                if not json_resource_exists_on_disk(obj, disk_json_names):
                    dead_file_refs.add(obj_id)
                    print(f"[Cleanup] Удалён отсутствующий JSON PBXFileReference: {name} ({obj_id})")
            elif "Pythia410m" in name or "Pythia410m" in path:
                dead_file_refs.add(obj_id)
                print(f"[Cleanup] Удалена старая заглушка GGUF: {name} ({obj_id})")
            elif name.endswith(".gguf") or path.endswith(".gguf"):
                if not resource_exists_on_disk(obj, disk_gguf_names):
                    dead_file_refs.add(obj_id)
                    print(f"[Cleanup] Удалён отсутствующий GGUF PBXFileReference: {name} ({obj_id})")
        elif isa == "PBXGroup" and not os.path.isdir(templates_dir):
            if name == "model_setting_templates" or "model_setting_templates" in path:
                dead_group_ids.add(obj_id)
                print(f"[Cleanup] Удалена пустая группа PBXGroup: model_setting_templates ({obj_id})")

    # 2. Находим связанные PBXBuildFile
    dead_build_files = set()
    for obj_id, obj in list(objects.items()):
        if obj.get("isa") == "PBXBuildFile" and obj.get("fileRef") in dead_file_refs:
            dead_build_files.add(obj_id)

    all_dead_ids = dead_file_refs | dead_group_ids | dead_build_files

    # 3. Удаляем мёртвые объекты и чистим ссылки в children / files
    for dead_id in all_dead_ids:
        objects.pop(dead_id, None)

    for obj_id, obj in list(objects.items()):
        isa = obj.get("isa")
        if isa == "PBXGroup" and "children" in obj:
            obj["children"] = [cid for cid in obj["children"] if cid not in all_dead_ids]
        elif isa == "PBXResourcesBuildPhase" and "files" in obj:
            seen_refs = set()
            seen_names = set()
            cleaned_files = []
            for bf_id in obj["files"]:
                if bf_id in all_dead_ids:
                    continue
                bf = objects.get(bf_id)
                if not bf:
                    continue
                fref_id = bf.get("fileRef")
                if not fref_id or fref_id in all_dead_ids or fref_id not in objects:
                    objects.pop(bf_id, None)
                    continue
                fref_obj = objects.get(fref_id, {})
                res_name = fref_obj.get("name") or os.path.basename(fref_obj.get("path", ""))
                if fref_id in seen_refs or (res_name and res_name in seen_names):
                    print(f"[Cleanup] Удалён дубликат ресурса из PBXResourcesBuildPhase: {res_name}")
                    objects.pop(bf_id, None)
                    continue
                seen_refs.add(fref_id)
                if res_name:
                    seen_names.add(res_name)
                cleaned_files.append(bf_id)
            obj["files"] = cleaned_files


def find_group_for_rel_dir(objects: dict, main_group_id: str, rel_dir: str) -> str:
    """Находит или создаёт иерархию PBXGroup для указанного относительного пути (например, LLMFarm/Lib)."""
    if not rel_dir or rel_dir == ".":
        return main_group_id

    parts = rel_dir.split("/")
    current_group_id = main_group_id

    for part in parts:
        group_obj = objects.get(current_group_id, {})
        children = group_obj.get("children", [])
        found_id = None

        for cid in children:
            child = objects.get(cid, {})
            if child.get("isa") == "PBXGroup":
                c_path = child.get("path", "")
                c_name = child.get("name", "")
                if c_path == part or c_name == part or os.path.basename(c_path) == part:
                    found_id = cid
                    break

        if found_id:
            current_group_id = found_id
        else:
            new_gid = gen_xcode_id()
            objects[new_gid] = {
                "isa": "PBXGroup",
                "children": [],
                "path": part,
                "sourceTree": "<group>",
            }
            group_obj.setdefault("children", []).append(new_gid)
            current_group_id = new_gid

    return current_group_id


def sync_swift_files(objects: dict, main_group_id: str, sources_phase_id: str) -> int:
    """Добавляет в PBXSourcesBuildPhase все .swift файлы из LLMFarm/, которых ещё нет в проекте."""
    existing_swift_names = set()
    for obj in objects.values():
        if obj.get("isa") == "PBXFileReference":
            path = obj.get("path", "")
            name = obj.get("name") or os.path.basename(path)
            if name.endswith(".swift"):
                existing_swift_names.add(name)

    disk_swift_files = sorted(glob.glob("LLMFarm/**/*.swift", recursive=True))
    added_count = 0

    for rel_path in disk_swift_files:
        norm_path = rel_path.replace("\\", "/")
        file_name = os.path.basename(norm_path)
        if file_name in existing_swift_names:
            continue

        rel_dir = os.path.dirname(norm_path)
        parent_group_id = find_group_for_rel_dir(objects, main_group_id, rel_dir)

        fref_id = gen_xcode_id()
        bfile_id = gen_xcode_id()

        objects[fref_id] = {
            "isa": "PBXFileReference",
            "lastKnownFileType": "sourcecode.swift",
            "path": file_name,
            "sourceTree": "<group>",
        }
        objects[bfile_id] = {
            "isa": "PBXBuildFile",
            "fileRef": fref_id,
        }

        objects[parent_group_id].setdefault("children", []).append(fref_id)
        objects[sources_phase_id].setdefault("files", []).append(bfile_id)
        existing_swift_names.add(file_name)
        added_count += 1
        print(f"[Swift] Добавлен файл в проект: {norm_path}")

    return added_count


def sync_localizations(objects: dict, project_id: str, main_group_id: str, resources_phase_id: str) -> None:
    """Регистрирует ru.lproj / en.lproj Localizable.strings через PBXVariantGroup, если их ещё нет."""
    loc_paths = sorted(glob.glob("LLMFarm/Localization/*.lproj/Localizable.strings"))
    if not loc_paths:
        return

    project_obj = objects.get(project_id, {})
    known_regions = set(project_obj.get("knownRegions", ["en", "Base"]))
    for p in loc_paths:
        lang = os.path.basename(os.path.dirname(p)).replace(".lproj", "")
        known_regions.add(lang)
    project_obj["knownRegions"] = sorted(known_regions)

    variant_group_id = None
    for obj_id, obj in objects.items():
        if obj.get("isa") == "PBXVariantGroup" and obj.get("name") == "Localizable.strings":
            variant_group_id = obj_id
            break

    if not variant_group_id:
        variant_group_id = gen_xcode_id()
        objects[variant_group_id] = {
            "isa": "PBXVariantGroup",
            "children": [],
            "name": "Localizable.strings",
            "sourceTree": "<group>",
        }
        loc_group_id = find_group_for_rel_dir(objects, main_group_id, "LLMFarm/Localization")
        objects[loc_group_id].setdefault("children", []).append(variant_group_id)

        bfile_id = gen_xcode_id()
        objects[bfile_id] = {
            "isa": "PBXBuildFile",
            "fileRef": variant_group_id,
        }
        objects[resources_phase_id].setdefault("files", []).append(bfile_id)

    variant_group = objects[variant_group_id]
    existing_langs = set()
    for cid in variant_group.get("children", []):
        cobj = objects.get(cid, {})
        if cobj.get("name"):
            existing_langs.add(cobj["name"])

    for p in loc_paths:
        lang = os.path.basename(os.path.dirname(p)).replace(".lproj", "")
        if lang in existing_langs:
            continue
        ref_id = gen_xcode_id()
        objects[ref_id] = {
            "isa": "PBXFileReference",
            "lastKnownFileType": "text.plist.strings",
            "name": lang,
            "path": f"{lang}.lproj/Localizable.strings",
            "sourceTree": "<group>",
        }
        variant_group.setdefault("children", []).append(ref_id)
        print(f"[Localization] Добавлена локализация: {lang}.lproj/Localizable.strings")


def sync_project() -> None:
    sanitize_and_validate_strings()

    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"
    if not os.path.exists(pbx_path):
        raise FileNotFoundError(f"Не найден файл проекта: {pbx_path}")

    json_bytes = subprocess.check_output(["plutil", "-convert", "json", "-o", "-", pbx_path])
    pbx = json.loads(json_bytes.decode("utf-8"))
    objects = pbx["objects"]
    root_id = pbx["rootObject"]
    root_project = objects[root_id]
    main_group_id = root_project["mainGroup"]

    target_id = None
    for tid in root_project.get("targets", []):
        tobj = objects.get(tid, {})
        if tobj.get("name") == "LLMFarm" or tobj.get("productType") == "com.apple.product-type.application":
            target_id = tid
            break

    if not target_id:
        raise RuntimeError("Не удалось найти основной таргет LLMFarm в project.pbxproj")

    target_obj = objects[target_id]
    sources_phase_id = None
    resources_phase_id = None
    for phase_id in target_obj.get("buildPhases", []):
        isa = objects.get(phase_id, {}).get("isa")
        if isa == "PBXSourcesBuildPhase":
            sources_phase_id = phase_id
        elif isa == "PBXResourcesBuildPhase":
            resources_phase_id = phase_id

    if not sources_phase_id or not resources_phase_id:
        raise RuntimeError("Не найдены фазы сборки Sources/Resources для таргета LLMFarm")

    # 0. Очистка ссылок на любые отсутствующие .json/.gguf файлы и папку model_setting_templates
    prune_missing_and_duplicate_resources(objects)

    # 1. Синхронизация Swift-файлов
    added_swift = sync_swift_files(objects, main_group_id, sources_phase_id)

    # 2. Синхронизация локализаций
    sync_localizations(objects, root_id, main_group_id, resources_phase_id)

    tmp_json = pbx_path + ".tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(pbx, f, indent=2, ensure_ascii=False)

    subprocess.check_call(["plutil", "-convert", "xml1", "-o", pbx_path, tmp_json])
    os.remove(tmp_json)
    print(f"[Done] project.pbxproj успешно синхронизирован (добавлено Swift-файлов: {added_swift}).")


if __name__ == "__main__":
    sync_project()
