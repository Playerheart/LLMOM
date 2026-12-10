#!/usr/bin/env python3
"""
Автоматический патч для LLMFarm (llmfarm_core):
1. Определяет актуальное имя поля flash attention в struct llama_context_params (flash_attn_type / flash_attn).
2. Заменяет обращения к устаревшему flash_attn в Swift-файлах llmfarm_core.
3. Удаляет ссылки на несуществующий LLamaMTPHelper и безопасно выносит throw за пределы catchException.
"""

from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_SWIFT_DIR = REPO_ROOT / "llmfarm_core.swift/Sources/llmfarm_core"
LLAMA_SWIFT = CORE_SWIFT_DIR / "LLaMa.swift"
LLAMA_HEADER = REPO_ROOT / "llmfarm_core.swift/llama.cpp/include/llama.h"


def detect_flash_attn_field(header_path: Path) -> str:
    """Определяет актуальное имя поля flash attention в struct llama_context_params."""
    if not header_path.exists():
        return "flash_attn_type"

    content = header_path.read_text(encoding="utf-8", errors="ignore")
    match = re.search(
        r"struct\s+llama_context_params\s*\{(.*?)\}\s*llama_context_params\s*;",
        content,
        flags=re.DOTALL,
    )
    block = match.group(1) if match else content

    if re.search(r"\bflash_attn_type\b", block):
        return "flash_attn_type"
    if re.search(r"\bflash_attn\b", block):
        return "flash_attn"
    return "flash_attn_type"


def patch_flash_attn_in_core(core_dir: Path, flash_field: str) -> int:
    """Заменяет .flash_attn на актуальное поле во всех .swift файлах llmfarm_core."""
    if not core_dir.exists():
        return 0

    updated_files = 0
    for swift_file in core_dir.rglob("*.swift"):
        original = swift_file.read_text(encoding="utf-8", errors="ignore")
        updated = re.sub(
            r"(\b(?:context_?[Pp]arams|ctx_?params|cparams)\s*\.\s*)flash_attn\b",
            rf"\g<1>{flash_field}",
            original,
        )
        if updated != original:
            swift_file.write_text(updated, encoding="utf-8")
            print(f"[OK] flash_attn -> {flash_field} в {swift_file.relative_to(REPO_ROOT)}")
            updated_files += 1

    return updated_files


def _find_matching_brace(text: str, open_brace_idx: int) -> int:
    """Возвращает индекс закрывающей '}' для открывающей '{' по индексу open_brace_idx."""
    depth = 0
    in_string = False
    escape = False
    pos = open_brace_idx

    while pos < len(text):
        ch = text[pos]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return pos
        pos += 1

    return -1


def fix_catch_exception_blocks(text: str) -> str:
    """
    Приводит вызовы ExceptionCather.catchException к корректному состоянию:
    - если внутри блока есть `throw`, сохраняет ошибку в локальную переменную и выбрасывает её
      после закрывающей `}`, чтобы замыкание оставалось небросающим;
    - если замыкание внутри не выбрасывает ошибок (и сам catchException не помечен throws),
      убирает лишний `try` перед `ExceptionCather.catchException`.
    """
    call_pattern = re.compile(r"(?:try\s+)?ExceptionCather\.catchException\s*\{")
    result: list[str] = []
    idx = 0
    err_counter = 0

    while True:
        match = call_pattern.search(text, idx)
        if not match:
            result.append(text[idx:])
            break

        brace_open = text.find("{", match.start())
        brace_close = _find_matching_brace(text, brace_open)
        if brace_close == -1:
            result.append(text[idx:])
            break

        line_start = text.rfind("\n", 0, match.start()) + 1
        indent_match = re.match(r"[ \t]*", text[line_start : match.start()])
        indent = indent_match.group(0) if indent_match else ""

        body = text[brace_open + 1 : brace_close]
        has_throw = re.search(r"\bthrow\b", body) is not None

        if has_throw:
            err_var = f"_mtpCaughtError_{err_counter}"
            err_counter += 1
            sanitized_body = re.sub(
                r"^([ \t]*)throw\s+(.+)$",
                rf"\1{err_var} = \2",
                body,
                flags=re.MULTILINE,
            )
            replacement = (
                f"{indent}var {err_var}: Error? = nil\n"
                f"{indent}ExceptionCather.catchException {{{sanitized_body}}}\n"
                f"{indent}if let _err = {err_var} {{\n"
                f"{indent}    throw _err\n"
                f"{indent}}}"
            )
            result.append(text[idx:line_start])
            result.append(replacement)
            idx = brace_close + 1
            print(f"[OK] Вынесен throw из ExceptionCather.catchException ({err_var})")
        else:
            clean_call = f"{indent}ExceptionCather.catchException {{{body}}}"
            result.append(text[idx:line_start])
            result.append(clean_call)
            idx = brace_close + 1

    return "".join(result)


def patch_llama_swift(swift_path: Path, flash_field: str) -> bool:
    """Обновляет LLaMa.swift: убирает ссылки на LLamaMTPHelper, чинит catchException и flash_attn."""
    if not swift_path.exists():
        print(f"[WARN] Файл не найден: {swift_path}")
        return False

    original = swift_path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"^.*LLamaMTPHelper[^\n]*\n?", "", original, flags=re.MULTILINE)
    text = fix_catch_exception_blocks(text)
    text = re.sub(
        r"(\b(?:context_?[Pp]arams|ctx_?params|cparams)\s*\.\s*)flash_attn\b",
        rf"\g<1>{flash_field}",
        text,
    )

    if text != original:
        swift_path.write_text(text, encoding="utf-8")
        print(f"[OK] Обновлён {swift_path.relative_to(REPO_ROOT)}")
        return True

    print(f"[INFO] Изменения в {swift_path.relative_to(REPO_ROOT)} не потребовались")
    return False


def main() -> int:
    flash_field = detect_flash_attn_field(LLAMA_HEADER)
    print(f"[INFO] Поле flash attention в llama.h: {flash_field}")
    patch_flash_attn_in_core(CORE_SWIFT_DIR, flash_field)
    patch_llama_swift(LLAMA_SWIFT, flash_field)
    return 0


if __name__ == "__main__":
    sys.exit(main())
