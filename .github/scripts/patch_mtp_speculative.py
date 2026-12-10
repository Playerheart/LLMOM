#!/usr/bin/env python3
"""
Автоматический патч для LLMFarm (llmfarm_core):
1. Исправляет несовместимость llama_context_params.flash_attn -> flash_attn_type в новых версиях llama.cpp.
2. Защищает вызов llama_model_get_vocab при nil-модели и выбрасывает NSError с native-логом вместо silent false.
"""

from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
LLAMA_SWIFT = REPO_ROOT / "llmfarm_core.swift/Sources/llmfarm_core/LLaMa.swift"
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


def patch_llama_swift(swift_path: Path, flash_field: str) -> bool:
    if not swift_path.exists():
        print(f"[WARN] Файл не найден: {swift_path}")
        return False

    original = swift_path.read_text(encoding="utf-8", errors="ignore")
    text = original

    # 1. Заменяем устаревшее обращение .flash_attn на актуальное поле из llama.h
    text = re.sub(
        r"\b(context_[Pp]arams)\.flash_attn\b",
        rf"\1.{flash_field}",
        text,
    )

    # 2. Исправляем блок загрузки модели и получения vocab, чтобы при nil выбрасывалась ошибка с native-логом
    load_block_pattern = re.compile(
        r"self\.model\s*=\s*llama_model_load_from_file\s*\(\s*path\s*,\s*model_params\s*\)\s*;?\s*"
        r"(?:if\s+self\.model\s*==\s*nil\s*\{.*?\}\s*;?\s*)?"
        r"(?:self\.vocab\s*=\s*llama_model_get_vocab\s*\(\s*model\s*\)\s*;?)?",
        flags=re.DOTALL,
    )

    replacement_load_block = (
        "self.model = llama_model_load_from_file(path, model_params)\n"
        "            guard let loadedModel = self.model else {\n"
        '                let msg = "Stage failed: llama_model_load_from_file returned nil (use_mmap=\\(model_params.use_mmap), n_gpu_layers=\\(model_params.n_gpu_layers))"\n'
        "                LLamaMTPHelper.appendNativeLog(msg)\n"
        '                throw NSError(domain: "LLMFarm.LLaMa", code: 1001, userInfo: [NSLocalizedDescriptionKey: msg])\n'
        "            }\n"
        "            self.vocab = llama_model_get_vocab(loadedModel)"
    )

    if load_block_pattern.search(text):
        text = load_block_pattern.sub(replacement_load_block, text, count=1)

    # 3. Заменяем оставшиеся `if self.model == nil { return false }` внутри load_model на выбрасывание NSError
    text = re.sub(
        r"if\s+self\.model\s*==\s*nil\s*\{\s*return\s+false\s*\}",
        'let msg = "Stage failed: self.model is nil"\n'
        "        LLamaMTPHelper.appendNativeLog(msg)\n"
        '        throw NSError(domain: "LLMFarm.LLaMa", code: 1002, userInfo: [NSLocalizedDescriptionKey: msg])',
        text,
    )

    if text != original:
        swift_path.write_text(text, encoding="utf-8")
        print(f"[OK] Обновлён {swift_path} (поле flash attention: {flash_field})")
        return True

    print(f"[INFO] Изменения для {swift_path} не потребовались")
    return False


def main() -> int:
    flash_field = detect_flash_attn_field(LLAMA_HEADER)
    print(f"[INFO] Используется поле flash attention: {flash_field}")
    patch_llama_swift(LLAMA_SWIFT, flash_field)
    return 0


if __name__ == "__main__":
    sys.exit(main())
