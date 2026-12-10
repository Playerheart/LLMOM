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
    """Генерирует чистый Swift-хелпер LLamaMTPHelper.swift с проверкой метаданных GGUF через llama.h."""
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
    public private(set) var nextnPredictLayers: Int = 0

    public init(modelPath: String, llamaModel: OpaquePointer?, llamaContext: OpaquePointer?, nDraft: Int32 = 4) {
        self.nextnPredictLayers = Self.readNextNPredictLayers(from: llamaModel)
        let fileName = URL(fileURLWithPath: modelPath).lastPathComponent
        let lowerName = fileName.lowercased()
        let hasMTPTag = lowerName.contains("-mtp") || lowerName.contains("_mtp") || self.nextnPredictLayers > 0

        guard hasMTPTag, let ctx = llamaContext else {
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
            print("[LLMFarm MTP] Активирован встроенный draft-mtp (nextn_predict_layers=\\(nextnPredictLayers)) для \\(fileName)")
        }
    }

    public static func readNextNPredictLayers(from model: OpaquePointer?) -> Int {
        guard let model = model else { return 0 }
        let keys = ["qwen35.nextn_predict_layers", "nextn_predict_layers"]
        var buf = [CChar](repeating: 0, count: 64)
        for key in keys {
            let res = key.withCString { cKey in
                llama_model_meta_val_str(model, cKey, &buf, buf.count)
            }
            if res > 0 {
                let valStr = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if let intVal = Int(valStr), intVal > 0 {
                    return intVal
                }
            }
        }
        return 0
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
        return """//
//  LLamaMTPHelper.swift
//  Автоматически сгенерировано в CI (.github/scripts/patch_mtp_speculative.py)
//

import Foundation
import llama

public final class LLamaMTPHelper {
    public private(set) var isActive: Bool = false
    public private(set) var nextnPredictLayers: Int = 0

    public init(modelPath: String, llamaModel: OpaquePointer?, llamaContext: OpaquePointer?, nDraft: Int32 = 4) {
        self.nextnPredictLayers = Self.readNextNPredictLayers(from: llamaModel)
        let fileName = URL(fileURLWithPath: modelPath).lastPathComponent
        let lowerName = fileName.lowercased()
        if lowerName.contains("-mtp") || lowerName.contains("_mtp") || self.nextnPredictLayers > 0 {
            print("[LLMFarm MTP] Обнаружен MTP-слой в GGUF (nextn_predict_layers=\\(nextnPredictLayers)) для \\(fileName); используется стандартный P-core decode.")
        }
    }

    public static func readNextNPredictLayers(from model: OpaquePointer?) -> Int {
        guard let model = model else { return 0 }
        let keys = ["qwen35.nextn_predict_layers", "nextn_predict_layers"]
        var buf = [CChar](repeating: 0, count: 64)
        for key in keys {
            let res = key.withCString { cKey in
                llama_model_meta_val_str(model, cKey, &buf, buf.count)
            }
            if res > 0 {
                let valStr = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if let intVal = Int(valStr), intVal > 0 {
                    return intVal
                }
            }
        }
        return 0
    }
}
"""


def dump_core_diagnostics(core_sources_dir, target_swift):
    """Выводит в лог GitHub Actions структуру файлов llmfarm_core и сигнатуры в LLaMa.swift."""
    swift_files = sorted(f for f in os.listdir(core_sources_dir) if f.endswith(".swift"))
    print(f"[MTP Diag] Файлы в {core_sources_dir}: {swift_files}")

    if not target_swift or not os.path.exists(target_swift):
        return

    with open(target_swift, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"[MTP Diag] Анализ {target_swift} (строк: {len(lines)}):")
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if any(k in stripped for k in ("context", "model", "llama_new_context", "llama_init_from_model", "llama_decode", "func predict", "func eval")):
            if len(stripped) <= 140:
                print(f"  L{idx}: {stripped}")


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

    dump_core_diagnostics(core_sources_dir, target_swift)

    if not target_swift:
        print("[MTP Patch] Файл LLaMa.swift не найден, хелпер добавлен как отдельный модуль.")
        return

    with open(target_swift, "r", encoding="utf-8") as f:
        src = f.read()

    if "LLamaMTPHelper" in src:
        print(f"[MTP Patch] {target_swift} уже пропатчен.")
        return

    # Поддержка различных объявлений context в LLaMa.swift (var context: OpaquePointer? / internal var context / etc.)
    patched_src, count = re.subn(
        r"((?:public\s+|internal\s+|private\s+)?var\s+context\s*:\s*OpaquePointer\??)",
        r"\1\n    public var mtpHelper: LLamaMTPHelper?",
        src,
        count=1,
    )

    if count > 0:
        patched_src = re.sub(
            r"((?:self\.)?context\s*=\s*llama_(?:new_context_with_model|init_from_model)\([^\n]+\))",
            r"\1\n        self.mtpHelper = LLamaMTPHelper(modelPath: path, llamaModel: self.model, llamaContext: self.context)",
            patched_src,
            count=1,
        )
        with open(target_swift, "w", encoding="utf-8") as f:
            f.write(patched_src)
        print(f"[MTP Patch] Успешно интегрирован LLamaMTPHelper в {target_swift}")
    else:
        print(f"[MTP Patch] Не найдено стандартное объявление context в {target_swift}, оставлен LLamaMTPHelper.swift")


if __name__ == "__main__":
    inject_mtp_into_llmfarm_core()
