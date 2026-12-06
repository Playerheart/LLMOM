import os
import re
import hashlib


def sync_swift_files():
    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"
    with open(pbx_path, "r", encoding="utf-8") as f:
        content = f.read()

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

    # Находим ВСЕ секции PBXSourcesBuildPhase в project.pbxproj
    sources_pattern = (
        r'([A-F0-9]{24}\s*/\*\s*Sources\s*\*/\s*=\s*\{\s*'
        r'isa = PBXSourcesBuildPhase;\s*'
        r'buildActionMask = [^;]+;\s*'
        r'files = \(\s*)(.*?)(\s*\);)'
    )

    phases = list(re.finditer(sources_pattern, content, re.DOTALL))
    if not phases:
        raise RuntimeError("Не удалось найти ни одной секции PBXSourcesBuildPhase в project.pbxproj")

    print(f"Найдено секций PBXSourcesBuildPhase: {len(phases)}")

    # Сначала убеждаемся, что все PBXFileReference существуют
    for filename, full_rel_path in swift_files:
        if f"/* {filename} */" not in content:
            file_ref_id = hashlib.md5(("fileref_" + full_rel_path).encode()).hexdigest()[:24].upper()
            file_ref_entry = (
                f'\t\t{file_ref_id} /* {filename} */ = {{'
                f'isa = PBXFileReference; '
                f'lastKnownFileType = sourcecode.swift; '
                f'name = "{filename}"; '
                f'path = "{full_rel_path}"; '
                f'sourceTree = SOURCE_ROOT; }};\n'
            )
            content = content.replace(
                "/* End PBXFileReference section */",
                file_ref_entry + "/* End PBXFileReference section */",
                1
            )

    # Обходим все секции Sources (с конца, чтобы не сбивались индексы при вставке)
    phases = list(re.finditer(sources_pattern, content, re.DOTALL))
    total_added = 0

    for idx, phase_match in enumerate(reversed(phases)):
        phase_num = len(phases) - idx
        sources_block = phase_match.group(2)
        new_source_lines = []
        new_build_file_entries = []

        for filename, full_rel_path in swift_files:
            # Если файл уже есть в этой конкретной секции Sources — пропускаем
            if re.search(r'\b' + re.escape(filename) + r'\b', sources_block):
                continue

            m_ref = re.search(
                r'([A-F0-9]{24})\s*/\*\s*' + re.escape(filename) + r'\s*\*/\s*=\s*\{isa = PBXFileReference',
                content
            )
            if not m_ref:
                continue
            file_ref_id = m_ref.group(1)

            build_file_id = hashlib.md5(
                f"buildfile_phase{phase_num}_{full_rel_path}".encode()
            ).hexdigest()[:24].upper()

            new_build_file_entries.append(
                f'\t\t{build_file_id} /* {filename} in Sources */ = {{'
                f'isa = PBXBuildFile; '
                f'fileRef = {file_ref_id} /* {filename} */; }};\n'
            )
            new_source_lines.append(
                f'\t\t\t\t{build_file_id} /* {filename} in Sources */,\n'
            )
            print(f"[Sources #{phase_num}] Добавлен: {full_rel_path}")
            total_added += 1

        if new_source_lines:
            # Вставляем в files = (...) текущей секции
            insert_pos = phase_match.start(2)
            content = (
                content[:insert_pos]
                + "".join(new_source_lines)
                + content[insert_pos:]
            )
            # Добавляем соответствующие PBXBuildFile записи
            content = content.replace(
                "/* End PBXBuildFile section */",
                "".join(new_build_file_entries) + "/* End PBXBuildFile section */",
                1
            )

    with open(pbx_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Готово! Всего добавлено записей в Sources: {total_added}")


if __name__ == "__main__":
    sync_swift_files()
