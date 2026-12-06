import os
import json
import hashlib
import subprocess


def sanitize_and_validate_strings():
    loc_files = [
        "LLMFarm/Localization/en.lproj/Localizable.strings",
        "LLMFarm/Localization/ru.lproj/Localizable.strings",
    ]
    for path in loc_files:
        if not os.path.exists(path):
            print(f"[Localization] Предупреждение: файл не найден {path}")
            continue
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()

        # Удаляем случайные markdown-обёртки (```), если они попали при копировании
        cleaned = [line for line in lines if not line.strip().startswith("```")]
        if len(cleaned) != len(lines):
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(cleaned)
            print(f"[Localization] Очищены markdown-теги из {path}")

        subprocess.check_call(["plutil", "-lint", path])
        print(f"[Localization] Проверен синтаксис: {path}")


def sync_project():
    sanitize_and_validate_strings()

    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"
    json_bytes = subprocess.check_output(["plutil", "-convert", "json", "-o", "-", pbx_path])
    pbx = json.loads(json_bytes.decode("utf-8"))
    objects = pbx["objects"]

    # 1. Синхронизация Swift-файлов
    search_dirs = ["LLMFarm"]
    excluded_dirs = {
        ".git", ".github", "build", "Pods", "Carthage",
        "llmfarm_core.swift", "swift-markdown-ui", "SimilaritySearchKit",
        "LLMFarm.xcodeproj", "LLMFarm.xcworkspace", "Preview Content"
    }

    swift_files = []
    for base_dir in search_dirs:
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in excluded_dirs]
            for file in files:
                if file.endswith(".swift"):
                    full_rel_path = os.path.join(root, file)
                    swift_files.append((file, full_rel_path))

    existing_refs = {}
    for obj_id, obj in objects.items():
        if obj.get("isa") == "PBXFileReference":
            name = obj.get("name") or os.path.basename(obj.get("path", ""))
            if name.endswith(".swift"):
                existing_refs[name] = obj_id

    for filename, full_rel_path in swift_files:
        if filename not in existing_refs:
            ref_id = hashlib.md5(("fileref_" + full_rel_path).encode()).hexdigest()[:24].upper()
            objects[ref_id] = {
                "isa": "PBXFileReference",
                "lastKnownFileType": "sourcecode.swift",
                "name": filename,
                "path": full_rel_path,
                "sourceTree": "SOURCE_ROOT",
            }
            existing_refs[filename] = ref_id
            print(f"[PBXFileReference] Создан: {full_rel_path}")

    # 2. Регистрация Localizable.strings (PBXVariantGroup)
    variant_group_id = "LOCVARGRP000000000000001"
    loc_children = []
    for lang in ["en", "ru"]:
        rel_path = f"LLMFarm/Localization/{lang}.lproj/Localizable.strings"
        if os.path.exists(rel_path):
            fref_id = f"LOCFREF00000000000000{lang.upper()}"
            objects[fref_id] = {
                "isa": "PBXFileReference",
                "lastKnownFileType": "text.plist.strings",
                "name": lang,
                "path": rel_path,
                "sourceTree": "SOURCE_ROOT",
            }
            loc_children.append(fref_id)

    has_existing_loc = False
    for obj_id, obj in objects.items():
        if obj.get("isa") == "PBXVariantGroup" and obj.get("name") == "Localizable.strings":
            has_existing_loc = True
            variant_group_id = obj_id
            break

    if not has_existing_loc and loc_children:
        objects[variant_group_id] = {
            "isa": "PBXVariantGroup",
            "children": loc_children,
            "name": "Localizable.strings",
            "sourceTree": "<group>",
        }
        print("[Localization] Создана группа PBXVariantGroup для Localizable.strings")

    # 3. Добавление файлов в Sources и Resources основных таргетов
    total_added = 0
    for obj_id, obj in objects.items():
        if obj.get("isa") == "PBXNativeTarget":
            target_name = obj.get("name", "")
            product_type = obj.get("productType", "")
            if "test" in target_name.lower() or "unit-test" in product_type or "ui-testing" in product_type:
                continue

            for phase_id in obj.get("buildPhases", []):
                phase_obj = objects.get(phase_id)
                if not phase_obj:
                    continue

                if phase_obj.get("isa") == "PBXSourcesBuildPhase":
                    files_list = phase_obj.setdefault("files", [])
                    compiled_names = set()
                    for build_file_id in files_list:
                        bf = objects.get(build_file_id)
                        fref = objects.get(bf.get("fileRef", "")) if bf else None
                        if fref:
                            fname = fref.get("name") or os.path.basename(fref.get("path", ""))
                            if fname.endswith(".swift"):
                                compiled_names.add(fname)

                    for filename, full_rel_path in swift_files:
                        if filename in compiled_names:
                            continue
                        ref_id = existing_refs[filename]
                        build_file_id = hashlib.md5(
                            f"buildfile_{phase_id}_{full_rel_path}".encode()
                        ).hexdigest()[:24].upper()
                        objects[build_file_id] = {
                            "isa": "PBXBuildFile",
                            "fileRef": ref_id,
                        }
                        files_list.append(build_file_id)
                        print(f"[{target_name} Sources] Добавлен: {full_rel_path}")
                        total_added += 1

                elif phase_obj.get("isa") == "PBXResourcesBuildPhase" and loc_children:
                    res_list = phase_obj.setdefault("files", [])
                    already_has_loc = any(
                        objects.get(bf_id, {}).get("fileRef") == variant_group_id
                        for bf_id in res_list
                    )
                    if not already_has_loc:
                        res_bf_id = hashlib.md5(
                            f"res_loc_{phase_id}".encode()
                        ).hexdigest()[:24].upper()
                        objects[res_bf_id] = {
                            "isa": "PBXBuildFile",
                            "fileRef": variant_group_id,
                        }
                        res_list.append(res_bf_id)
                        print(f"[{target_name} Resources] Добавлен Localizable.strings")

    json_str = json.dumps(pbx)
    subprocess.run(
        ["plutil", "-convert", "xml1", "-o", pbx_path, "-"],
        input=json_str.encode("utf-8"),
        check=True
    )
    subprocess.check_call(["plutil", "-lint", pbx_path])
    print(f"Готово! Добавлено Swift-файлов: {total_added}")


if __name__ == "__main__":
    sync_project()
