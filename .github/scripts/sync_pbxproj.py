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

    # Если файлы лежат в других директориях проекта (например, Shared/ или в корне)
    for item in os.listdir("."):
        if os.path.isdir(item) and item not in excluded_dirs and item not in search_dirs:
            search_dirs.append(item)

    swift_files = []
    # Проверяем также корень репозитория
    for file in os.listdir("."):
        if file.endswith(".swift") and file != "Package.swift":
            swift_files.append((file, file))

    for base_dir in search_dirs:
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in excluded_dirs]
            for file in files:
                if file.endswith(".swift"):
                    full_rel_path = os.path.join(root, file)
                    swift_files.append((file, full_rel_path))

    sources_pattern = (
        r'(/\* Sources \*/\s*=\s*\{\s*'
        r'isa = PBXSourcesBuildPhase;\s*'
        r'buildActionMask = [^;]+;\s*'
        r'files = \(\s*)(.*?)(\s*\);)'
    )
    sources_match = re.search(sources_pattern, content, re.DOTALL)
    if not sources_match:
        raise RuntimeError("Не удалось найти PBXSourcesBuildPhase в project.pbxproj")

    sources_block = sources_match.group(2)
    added = 0

    for filename, full_rel_path in swift_files:
        if re.search(r'\b' + re.escape(filename) + r'\b', sources_block):
            continue

        file_ref_id = hashlib.md5(("fileref_" + full_rel_path).encode()).hexdigest()[:24].upper()
        build_file_id = hashlib.md5(("buildfile_" + full_rel_path).encode()).hexdigest()[:24].upper()

        if f"/* {filename} */" not in content:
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
        else:
            m_ref = re.search(
                r'([A-F0-9]{24})\s*/\*\s*' + re.escape(filename) + r'\s*\*/\s*=\s*\{isa = PBXFileReference',
                content
            )
            if m_ref:
                file_ref_id = m_ref.group(1)

        build_file_entry = (
            f'\t\t{build_file_id} /* {filename} in Sources */ = {{'
            f'isa = PBXBuildFile; '
            f'fileRef = {file_ref_id} /* {filename} */; }};\n'
        )
        content = content.replace(
            "/* End PBXBuildFile section */",
            build_file_entry + "/* End PBXBuildFile section */",
            1
        )

        sources_match = re.search(sources_pattern, content, re.DOTALL)
        new_source_line = f'\t\t\t\t{build_file_id} /* {filename} in Sources */,\n'
        content = (
            content[:sources_match.start(2)]
            + new_source_line
            + content[sources_match.start(2):]
        )
        sources_block += new_source_line
        print(f"Добавлен в проект: {full_rel_path}")
        added += 1

    with open(pbx_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"Всего добавлено файлов: {added}")

    # Диагностика: проверяем, существуют ли вообще объявления в репозитории
    found_symbols = {"VoiceAssistantManager": False, "ModelPresetDetector": False}
    for filename, full_rel_path in swift_files:
        try:
            with open(full_rel_path, "r", encoding="utf-8", errors="ignore") as sf:
                text = sf.read()
                for sym in found_symbols:
                    if re.search(rf'\b(class|struct|actor|enum)\s+{sym}\b', text):
                        found_symbols[sym] = True
                        print(f"[OK] Символ {sym} найден в файле: {full_rel_path}")
        except OSError:
            pass

    for sym, is_found in found_symbols.items():
        if not is_found:
            print(f"[ВНИМАНИЕ] Объявление '{sym}' НЕ НАЙДЕНО ни в одном .swift файле репозитория!")


if __name__ == "__main__":
    sync_swift_files()
