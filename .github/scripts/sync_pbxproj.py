import os
import re
import hashlib


def sync_swift_files():
    pbx_path = "LLMFarm.xcodeproj/project.pbxproj"
    with open(pbx_path, "r", encoding="utf-8") as f:
        content = f.read()

    swift_files = []
    for root, dirs, files in os.walk("LLMFarm"):
        if "Preview Content" in root:
            continue
        for file in files:
            if file.endswith(".swift"):
                rel_path = os.path.relpath(os.path.join(root, file), "LLMFarm")
                swift_files.append((file, rel_path))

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

    for filename, rel_path in swift_files:
        if re.search(r'\b' + re.escape(filename) + r'\b', sources_block):
            continue

        file_ref_id = hashlib.md5(("fileref_" + rel_path).encode()).hexdigest()[:24].upper()
        build_file_id = hashlib.md5(("buildfile_" + rel_path).encode()).hexdigest()[:24].upper()

        if f"/* {filename} */" not in content:
            file_ref_entry = (
                f'\t\t{file_ref_id} /* {filename} */ = {{'
                f'isa = PBXFileReference; '
                f'lastKnownFileType = sourcecode.swift; '
                f'name = "{filename}"; '
                f'path = "LLMFarm/{rel_path}"; '
                f'sourceTree = "<group>"; }};\n'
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
        print(f"Добавлен в проект: LLMFarm/{rel_path}")
        added += 1

    with open(pbx_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Всего добавлено файлов: {added}")


if __name__ == "__main__":
    sync_swift_files()
