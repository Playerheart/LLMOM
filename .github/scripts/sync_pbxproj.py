import os
import json
import hashlib
import subprocess


def sync_swift_files():
    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"

    # Конвертируем project.pbxproj в JSON через встроенный в macOS plutil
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

    # Собираем уже существующие PBXFileReference по имени файла и пути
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

    # Находим все PBXSourcesBuildPhase (кроме тестовых таргетов, если есть)
    source_phases = [
        (obj_id, obj)
        for obj_id, obj in objects.items()
        if obj.get("isa") == "PBXSourcesBuildPhase"
    ]
    print(f"Найдено секций PBXSourcesBuildPhase: {len(source_phases)}")

    total_added = 0
    for phase_idx, (phase_id, phase_obj) in enumerate(source_phases, start=1):
        files_list = phase_obj.setdefault("files", [])

        # Узнаём, какие имена .swift файлов уже есть в этой фазе компиляции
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
            print(f"[Sources #{phase_idx}] Добавлен: {full_rel_path}")
            total_added += 1

    # Сохраняем JSON обратно в project.pbxproj (Xcode 15/16/26 нативно читает JSON-pbxproj)
    with open(pbx_path, "w", encoding="utf-8") as f:
        json.dump(pbx, f, indent=2)

    # Проверяем валидность файла проекта через plutil -lint
    subprocess.check_call(["plutil", "-lint", pbx_path])
    print(f"Готово! Всего добавлено записей в Sources: {total_added}")


if __name__ == "__main__":
    sync_swift_files()
