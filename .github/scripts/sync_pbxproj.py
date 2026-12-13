# ... existing code ...
        subprocess.check_call(["plutil", "-lint", path])
        print(f"[Localization] Проверен синтаксис: {path}")


def prune_missing_and_duplicate_resources(objects: dict) -> None:
    """
    Удаляет из JSON-структуры project.pbxproj ссылки на отсутствующие файлы из
    удалённой папки model_setting_templates/, саму группу model_setting_templates
    и дубликаты в PBXResourcesBuildPhase.
    """
    templates_dir = os.path.join("LLMFarm", "model_setting_templates")
    existing_templates = set()
    if os.path.isdir(templates_dir):
        existing_templates = {f for f in os.listdir(templates_dir) if f.endswith(".json")}

    known_template_names = {
        "tinyllama.json",
        "phi3.json",
        "RWKV-4 Raven Eng.json",
        "llama.json",
        "gemma.json",
        "mistral.json",
        "qwen.json",
        "starcoder.json",
        "falcon.json",
        "gpt2.json",
        "mpt.json",
        "replit.json"
    }

    dead_file_refs = set()
    dead_group_ids = set()

    # 1. Находим PBXFileReference на отсутствующие шаблоны и группу model_setting_templates
    for obj_id, obj in list(objects.items()):
        isa = obj.get("isa")
        if isa == "PBXFileReference":
            path = obj.get("path", "")
            name = obj.get("name") or os.path.basename(path)
            is_template = ("model_setting_templates" in path) or (name in known_template_names)
            if is_template and name not in existing_templates:
                dead_file_refs.add(obj_id)
                print(f"[Cleanup] Удалён отсутствующий PBXFileReference: {name} ({obj_id})")
        elif isa == "PBXGroup" and not os.path.isdir(templates_dir):
            gname = obj.get("name") or os.path.basename(obj.get("path", ""))
            if gname == "model_setting_templates":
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


def sync_project():
    sanitize_and_validate_strings()

    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"
    json_bytes = subprocess.check_output(["plutil", "-convert", "json", "-o", "-", pbx_path])
    pbx = json.loads(json_bytes.decode("utf-8"))
    objects = pbx["objects"]

    # 0. Очистка ссылок на удалённую папку model_setting_templates и дубликатов ресурсов
    prune_missing_and_duplicate_resources(objects)

    # 1. Синхронизация Swift-файлов
# ... existing code ...
