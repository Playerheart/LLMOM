import os
import re
import glob


def find_llama_headers():
    """Ищет заголовки llama.h и common.h / speculative.h в собранном llama.xcframework или исходниках."""
    header_paths = []
    search_roots = [
        "llmfarm_core.swift/llama.cpp/build-apple/llama.xcframework",
        "llmfarm_core.swift/llama.cpp/include",
        "llmfarm_core.swift/llama.cpp/common",
        "llmfarm_core.swift/Sources",
    ]
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fname in filenames:
                if fname.endswith((".h", ".hpp", ".modulemap")):
                    header_paths.append(os.path.join(dirpath, fname))
    return header_paths


def check_mtp_symbol_availability(headers):
    """Проверяет, доступны ли символы speculative / draft-mtp в C-заголовках текущего модуля."""
    has_common_spec = False
    has_draft_mtp_enum = False

    for hpath in headers:
        try:
            with open(hpath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            if "common_speculative_init" in content:
                has_common_spec = True
            if "COMMON_SPECULATIVE_TYPE_DRAFT_MTP" in content:
                has_draft_mtp_enum = True
        except OSError:
            continue

    return has_common_spec and has_draft_mtp_enum


def generate_swift_mtp_helper(enable_native_c_speculative: bool) -> str:
    """Генерирует чистый Swift-хелпер LLamaMTPHelper.swift для пакета llmfarm_core."""
    if enable_native_c_speculative:
        return """//
//  LLamaMTPHelper.swift
//  Автоматически сгенерировано в CI (.github/scripts/patch_mtp_speculative.py)
//

import Foundation
import llama

public final class LLamaMTPHelper {
    private var specContext: OpaquePointer?
    public private(set) var isActive: Bool = false

    public init(modelPath: String, llamaContext: OpaquePointer?, nDraft: Int32 = 4) {
        let lowerName = URL(fileURLWithPath: modelPath).lastPathComponent.lowercased()
        guard lowerName.contains("-mtp") || lowerName.contains("_mtp"),
              let ctx = llamaContext else {
            return
        }

        var params = common_speculative_params()
        params.type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP
        params.n_max = nDraft
        params.n_min = 1
        params.p_min = 0.55

        if let spec = common_speculative_init(params, ctx) {
            self.specContext = spec
            self.isActive = true
            print("[LLMFarm MTP] Активирован встроенный draft-mtp для \\(URL(fileURLWithPath: modelPath).lastPathComponent)")
        }
    }

    public func draftTokens(promptTokens: [llama_token], lastToken: llama_token) -> [llama_token] {
        guard isActive, let spec = specContext else { return [] }
        var draftOut = [llama_token](repeating: 0, count: 8)
        let count = promptTokens.withUnsafeBufferPointer { buf -> Int32 in
            guard let base = buf.baseAddress else { return 0 }
            return common_speculative_draft(spec, base, Int32(buf.count), lastToken, &draftOut, Int32(draftOut.count))
        }
        if count > 0 {
            return Array(draftOut.prefix(Int(count)))
        }
        return []
    }

    public func acceptTokens(nAccepted: Int32) {
        guard isActive, let spec = specContext else { return }
        common_speculative_accept(spec, nAccepted)
    }

    deinit {
        if let spec = specContext {
            common_speculative_free(spec)
        }
    }
}
"""
    else:
        # Безопасный fallback, если common/speculative.h не включён в public headers llama.xcframework
        return """//
//  LLamaMTPHelper.swift
//  Автоматически сгенерировано в CI (.github/scripts/patch_mtp_speculative.py)
//

import Foundation

public final class LLamaMTPHelper {
    public private(set) var isActive: Bool = false

    public init(modelPath: String, llamaContext: OpaquePointer?, nDraft: Int32 = 4) {
        let lowerName = URL(fileURLWithPath: modelPath).lastPathComponent.lowercased()
        if lowerName.contains("-mtp") || lowerName.contains("_mtp") {
            print("[LLMFarm MTP] Обнаружена MTP-модель (\\(URL(fileURLWithPath: modelPath).lastPathComponent)); используется стандартный P-core decode.")
        }
    }
}
"""


def inject_mtp_into_llmfarm_core():
    core_sources_dir = "llmfarm_core.swift/Sources/llmfarm_core"
    if not os.path.isdir(core_sources_dir):
        candidates = glob.glob("llmfarm_core.swift/Sources/*")
        core_sources_dir = candidates[0] if candidates else ""

    if not core_sources_dir or not os.path.isdir(core_sources_dir):
        print("[MTP Patch] Папка исходников llmfarm_core не найдена, пропускаем.")
        return

    headers = find_llama_headers()
    can_use_c_spec = check_mtp_symbol_availability(headers)
    print(f"[MTP Patch] Доступность C API draft-mtp в заголовках: {can_use_c_spec}")

    helper_path = os.path.join(core_sources_dir, "LLamaMTPHelper.swift")
    helper_code = generate_swift_mtp_helper(enable_native_c_speculative=can_use_c_spec)
    with open(helper_path, "w", encoding="utf-8") as f:
        f.write(helper_code)
    print(f"[MTP Patch] Создан Swift-хелпер: {helper_path}")

    # Ищем LLaMa.swift (или основной класс модели в llmfarm_core) для подключения LLamaMTPHelper
    llama_swift_candidates = [
        os.path.join(core_sources_dir, "LLaMa.swift"),
        os.path.join(core_sources_dir, "Llama.swift"),
    ]
    target_swift = next((p for p in llama_swift_candidates if os.path.exists(p)), None)
    if not target_swift:
        for fname in os.listdir(core_sources_dir):
            if fname.endswith(".swift") and "llama" in fname.lower() and fname != "LLamaMTPHelper.swift":
                target_swift = os.path.join(core_sources_dir, fname)
                break

    if not target_swift:
        print("[MTP Patch] Файл LLaMa.swift не найден, хелпер добавлен как отдельный модуль.")
        return

    with open(target_swift, "r", encoding="utf-8") as f:
        src = f.read()

    if "LLamaMTPHelper" in src:
        print(f"[MTP Patch] {target_swift} уже пропатчен.")
        return

    # Добавляем свойство mtpHelper в класс LLaMa после объявления context
    patched_src, count = re.subn(
        r"(var\s+context\s*:\s*OpaquePointer\?)",
        r"\1\n    public var mtpHelper: LLamaMTPHelper?",
        src,
        count=1,
    )

    # Инициализируем mtpHelper сразу после создания llama_new_context_with_model / llama_init_from_model
    if count > 0:
        patched_src = re.sub(
            r"(self\.context\s*=\s*llama_(?:new_context_with_model|init_from_model)\([^\n]+\))",
            r"\1\n        self.mtpHelper = LLamaMTPHelper(modelPath: path, llamaContext: self.context)",
            patched_src,
            count=1,
        )
        with open(target_swift, "w", encoding="utf-8") as f:
            f.write(patched_src)
        print(f"[MTP Patch] Успешно интегрирован LLamaMTPHelper в {target_swift}")
    else:
        print(f"[MTP Patch] Не найдено поле context в {target_swift}, оставлен только LLamaMTPHelper.swift")


if __name__ == "__main__":
    inject_mtp_into_llmfarm_core()
