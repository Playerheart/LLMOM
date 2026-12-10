#!/usr/bin/env python3
"""
Автоматический патч для LLMFarm (llmfarm_core):
1. Определяет актуальное имя поля flash attention в struct llama_context_params (flash_attn_type / flash_attn).
2. Заменяет обращения к устаревшему flash_attn в Swift-файлах llmfarm_core.
3. Удаляет ссылки на несуществующий LLamaMTPHelper и безопасно выносит throw за пределы catchException
   без нарушения баланса фигурных скобок.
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
    """Возвращает индекс закрывающей '}' для открывающей '{' с учётом строк и комментариев."""
    depth = 0
    in_string = False
    escape = False
    in_line_comment = False
    in_block_comment = False
    pos = open_brace_idx
    n = len(text)

    while pos < n:
        ch = text[pos]
        nxt = text[pos + 1] if pos + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            pos += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                pos += 2
                continue
            pos += 1
            continue

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            pos += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            pos += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            pos += 2
            continue
        if ch == '"':
            in_string = True
            pos += 1
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return pos

        pos += 1

    return -1


def fix_catch_exception_blocks(text: str) -> str:
    """
    Исправляет вызовы ExceptionCather.catchException:
    - если внутри блока есть `throw`, сохраняет ошибку в локальную переменную перед вызовом
      и пробрасывает её после закрывающей `}` этого же блока;
    - если `throw` внутри блока нет, убирает лишний `try` перед `ExceptionCather.catchException`.
    """
    call_pattern = re.compile(r"(try\s+)?(ExceptionCather\.catchException\s*\{)")
    result: list[str] = []
    idx = 0
    err_counter = 0

    while True:
        match = call_pattern.search(text, idx)
        if not match:
            result.append(text[idx:])
            break

        has_try = match.group(1) is not None
        brace_open = text.find("{", match.start(2))
        brace_close = _find_matching_brace(text, brace_open)
        if brace_close == -1:
            result.append(text[idx:])
            break

        line_start = text.rfind("\n", 0, match.start()) + 1
        indent_match = re.match(r"[ \t]*", text[line_start : match.start(2)])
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
            call_expr = f"{indent}{match.group(2)}{sanitized_body}}}"
            rethrow_tail = (
                f"\n{indent}if let _err = {err_var} {{\n"
                f"{indent}    throw _err\n"
                f"{indent}}}"
            )
            result.append(text[idx:line_start])
            result.append(f"{indent}var {err_var}: Error? = nil\n")
            result.append(call_expr)
            result.append(rethrow_tail)
            idx = brace_close + 1
            print(f"[OK] Вынесен throw из ExceptionCather.catchException ({err_var})")
        else:
            # Убираем только ключевое слово `try`, сохраняя остальной код и скобки нетронутыми
            if has_try:
                result.append(text[idx : match.start(1)])
                result.append(text[match.start(2) : brace_close + 1])
            else:
                result.append(text[idx : brace_close + 1])
            idx = brace_close + 1

    return "".join(result)


def balance_braces_if_needed(text: str) -> str:
    """Страховка баланса '{' и '}' в файле, если не хватает закрывающих скобок."""
    open_count = 0
    close_count = 0
    in_string = False
    escape = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue

        if ch == "{":
            open_count += 1
        elif ch == "}":
            close_count += 1
        i += 1

    missing = open_count - close_count
    if missing > 0:
        suffix = ("\n" + "}\n" * missing).rstrip() + "\n"
        print(f"[WARN] Добавлено недостающих закрывающих скобок '}}': {missing}")
        return text.rstrip() + suffix
    return text


def patch_llama_swift(swift_path: Path, flash_field: str) -> bool:
    """Обновляет LLaMa.swift: убирает LLamaMTPHelper, чинит catchException и flash_attn."""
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
    text = balance_braces_if_needed(text)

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
