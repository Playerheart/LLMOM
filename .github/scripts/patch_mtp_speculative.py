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


def fix_catch_exception_throws(text: str) -> str:
    """
    Если внутри ExceptionCather.catchException { ... } есть `throw ...`,
    сохраняет ошибку в локальную переменную и пробрасывает её после закрывающей `}`.
    """
    pattern = re.compile(
        r"(try\s+)?ExceptionCather\.catchException\s*\{",
        flags=re.MULTILINE,
    )

    result = []
    idx = 0
    while True:
        match = pattern.search(text, idx)
        if not match:
            result.append(text[idx:])
            break

        has_try = bool(match.group(1))
        brace_open = match.end() - 1

        # Находим парную закрывающую фигурную скобку
        depth = 0
        pos = brace_open
        brace_close = -1
        while pos < len(text):
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    brace_close = pos
                    break
            pos += 1

        if brace_close == -1:
            result.append(text[idx:])
            break

        body = text[brace_open + 1 : brace_close]
        if re.search(r"\bthrow\b", body):
            # Определяем отступ строки начала блока
            line_start = text.rfind("\n", 0, match.start()) + 1
            indent_match = re.match(r"[ \t]*", text[line_start : match.start()])
            indent = indent_match.group(0) if indent_match else ""

            err_var = f"_mtpCaughtError_{len(result)}"
            rebuilt_body = re.sub(
                r"^([ \t]*)throw\s+(.+)$",
                rf"\1{err_var} = \2",
                body,
                flags=re.MULTILINE,
            )

            prefix_block = (
                f"{indent}var {err_var}: Error? = nil\n"
                f"{indent}ExceptionCather.catchException {{{rebuilt_body}}}"
            )
            after_close = (
                f"\n{indent}if let _err = {err_var} {{\n"
                f"{indent}    throw _err\n"
                f"{indent}}}"
            )

            result.append(text[idx:line_start])
            result.append(prefix_block)
            result.append(after_close)
            idx = brace_close + 1
            print(f"[OK] Вынесен throw из ExceptionCather.catchException ({err_var})")
        else:
            # Убираем лишний `try` перед non-throwing catchException, если внутри нет throw
            if has_try:
                result.append(text[idx : match.start()])
                result.append(text[match.start() + len("try ") : brace_close + 1])
            else:
                result.append(text[idx : brace_close + 1])
            idx = brace_close + 1

    return "".join(result)


def clean_llama_mtp_code(text: str) -> str:
    """Удаляет несуществующие вызовы LLamaMTPHelper и лишние throw внутри closures."""
    text = re.sub(r"^.*LLamaMTPHelper[^\n]*\n?", "", text, flags=re.MULTILINE)
    text = fix_catch_exception_throws(text)
    return text


def patch_llama_swift(swift_path: Path, flash_field: str) -> bool:
    if not swift_path.exists():
        print(f"[WARN] Файл не найден: {swift_path}")
        return False

    original = swift_path.read_text(encoding="utf-8", errors="ignore")
    text = clean_llama_mtp_code(original)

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
