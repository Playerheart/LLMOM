import os
import json
import hashlib
import subprocess


def sync_swift_files():
    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"

    # Читаем project.pbxproj в JSON через встроенный в macOS plutil
    json_bytes = subprocess.check_output(["plutil", "-convert", "json", "-o", "-", pbx_path])
    pbx = json.loads(json_bytes.decode("utf-8"))

    objects = pbx["objects"]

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

    # Собираем уже существующие PBXFileReference по имени файла
    existing_refs = {}
    for obj_id, obj in objects.items():
        if obj.get("isa") == "PBXFileReference":
            name = obj.get("name") or os.path.basename(obj.get("path", ""))
            if name.endswith(".swift"):
                existing_refs[name] = obj_id

    # Создаём недостающие PBXFileReference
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

    # Находим PBXSourcesBuildPhase, относящиеся к таргетам приложения (не Tests)
    target_source_phases = []
    for obj_id, obj in objects.items():
        if obj.get("isa") == "PBXNativeTarget":
            target_name = obj.get("name", "")
            product_type = obj.get("productType", "")
            if "test" in target_name.lower() or "unit-test" in product_type or "ui-testing" in product_type:
                continue
            for phase_id in obj.get("buildPhases", []):
                phase_obj = objects.get(phase_id)
                if phase_obj and phase_obj.get("isa") == "PBXSourcesBuildPhase":
                    target_source_phases.append((target_name, phase_id, phase_obj))

    if not target_source_phases:
        raise RuntimeError("Не найдена ни одна секция PBXSourcesBuildPhase для таргетов приложения!")

    total_added = 0
    for target_name, phase_id, phase_obj in target_source_phases:
        files_list = phase_obj.setdefault("files", [])

        compiled_names = set()
        for build_file_id in files_list:
            bf = objects.get(build_file_id)
            if not bf:
                continue
            fref = objects.get(bf.get("fileRef", ""))
            if not fref:
                continue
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

    # Конвертируем JSON в XML1 plist (формат, который нативно поддерживают и Xcode, и plutil)
    json_str = json.dumps(pbx)
    subprocess.run(
        ["plutil", "-convert", "xml1", "-o", pbx_path, "-"],
        input=json_str.encode("utf-8"),
        check=True
    )

    # Проверяем валидность файла проекта через plutil -lint
    subprocess.check_call(["plutil", "-lint", pbx_path])
    print(f"Готово! Всего добавлено записей в Sources: {total_added}")


if __name__ == "__main__":
    sync_swift_files()
