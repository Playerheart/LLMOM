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
    """Генерирует чистый Swift-хелпер LLamaMTPHelper.swift с проверкой метаданных GGUF и перехватом логов llama.cpp."""
    log_capture_block = """
    private static var recentNativeLogs: [String] = []
    private static let logLock = NSLock()

    public static var lastNativeErrorLog: String {
        logLock.lock()
        defer { logLock.unlock() }
        return recentNativeLogs.suffix(4).joined(separator: " | ")
    }

    public static func resetNativeLogs() {
        logLock.lock()
        recentNativeLogs.removeAll()
        logLock.unlock()
    }

    public static func installNativeLogCapture() {
        resetNativeLogs()
        llama_log_set({ _, text, _ in
            guard let text = text else { return }
            let line = String(cString: text).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { return }
            let lower = line.lowercased()
            if lower.contains("error") || lower.contains("unknown") || lower.contains("failed") ||
               lower.contains("arch") || lower.contains("tensor") || lower.contains("metal") ||
               lower.contains("invalid") || lower.contains("warn") {
                LLamaMTPHelper.logLock.lock()
                LLamaMTPHelper.recentNativeLogs.append(line)
                if LLamaMTPHelper.recentNativeLogs.count > 12 {
                    LLamaMTPHelper.recentNativeLogs.removeFirst()
                }
                LLamaMTPHelper.logLock.unlock()
            }
        }, nil)
    }

    public static func buildLoadError(fallback: String) -> NSError {
        let nativeDetail = lastNativeErrorLog
        let message = nativeDetail.isEmpty ? fallback : "\\(fallback): \\(nativeDetail)"
        return NSError(
            domain: "LLMFarm.llama",
            code: -1,
            userInfo: [NSLocalizedDescriptionKey: message]
        )
    }
"""

    if enable_native_c_speculative:
        return f"""//
//  LLamaMTPHelper.swift
//  Автоматически сгенерировано в CI (.github/scripts/patch_mtp_speculative.py)
//

import Foundation
import llama

public final class LLamaMTPHelper {{
    private var specContext: OpaquePointer?
    public private(set) var isActive: Bool = false
    public private(set) var nextnPredictLayers: Int = 0
    public private(set) var statusDescription: String = ""
{log_capture_block}
    public init(modelPath: String, llamaModel: OpaquePointer?, llamaContext: OpaquePointer?, nDraft: Int32 = 4) {{
        self.nextnPredictLayers = Self.readNextNPredictLayers(from: llamaModel)
        let fileName = URL(fileURLWithPath: modelPath).lastPathComponent
        let lowerName = fileName.lowercased()
        let hasMTPTag = lowerName.contains("-mtp") || lowerName.contains("_mtp") || self.nextnPredictLayers > 0

        guard hasMTPTag, let ctx = llamaContext else {{
            self.statusDescription = "Standard decode (no MTP layers)"
            return
        }}

        var params = common_speculative_params()
        params.type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP
        params.n_max = nDraft
        params.n_min = 1
        params.p_min = 0.55

        if let spec = common_speculative_init(params, ctx) {{
            self.specContext = spec
            self.isActive = true
            self.statusDescription = "draft-mtp active (nextn_predict_layers=\\(nextnPredictLayers))"
        }} else {{
            self.statusDescription = "MTP detected (nextn_predict_layers=\\(nextnPredictLayers)), fallback to P-core decode"
        }}
    }}

    public static func readNextNPredictLayers(from model: OpaquePointer?) -> Int {{
        guard let model = model else {{ return 0 }}
        let keys = ["qwen35.nextn_predict_layers", "nextn_predict_layers"]
        var buf = [CChar](repeating: 0, count: 64)
        for key in keys {{
            let res = key.withCString {{ cKey in
                llama_model_meta_val_str(model, cKey, &buf, buf.count)
            }}
            if res > 0 {{
                let valStr = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if let intVal = Int(valStr), intVal > 0 {{
                    return intVal
                }}
            }}
        }}
        return 0
    }}

    deinit {{
        if let spec = specContext {{
            common_speculative_free(spec)
        }}
    }}
}}
"""
    else:
        return f"""//
//  LLamaMTPHelper.swift
//  Автоматически сгенерировано в CI (.github/scripts/patch_mtp_speculative.py)
//

import Foundation
import llama

public final class LLamaMTPHelper {{
    public private(set) var isActive: Bool = false
    public private(set) var nextnPredictLayers: Int = 0
    public private(set) var statusDescription: String = ""
{log_capture_block}
    public init(modelPath: String, llamaModel: OpaquePointer?, llamaContext: OpaquePointer?, nDraft: Int32 = 4) {{
        self.nextnPredictLayers = Self.readNextNPredictLayers(from: llamaModel)
        let fileName = URL(fileURLWithPath: modelPath).lastPathComponent
        let lowerName = fileName.lowercased()
        if lowerName.contains("-mtp") || lowerName.contains("_mtp") || self.nextnPredictLayers > 0 {{
            self.statusDescription = "MTP layer verified in GGUF (nextn_predict_layers=\\(nextnPredictLayers)); P-core decode"
        }} else {{
            self.statusDescription = "Standard GGUF (no MTP layers)"
        }}
    }}

    public static func readNextNPredictLayers(from model: OpaquePointer?) -> Int {{
        guard let model = model else {{ return 0 }}
        let keys = ["qwen35.nextn_predict_layers", "nextn_predict_layers"]
        var buf = [CChar](repeating: 0, count: 64)
        for key in keys {{
            let res = key.withCString {{ cKey in
                llama_model_meta_val_str(model, cKey, &buf, buf.count)
            }}
            if res > 0 {{
                let valStr = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
                if let intVal = Int(valStr), intVal > 0 {{
                    return intVal
                }}
            }}
        }}
        return 0
    }}
}}
"""


def insert_log_capture_in_llama_swift(src: str) -> str:
    """Находит объявление `func llm_load_model` в LLaMa.swift и безопасно вставляет вызов сразу после `{` тела функции."""
    if "LLamaMTPHelper.installNativeLogCapture()" in src:
        return src

    match = re.search(r"\bfunc\s+llm_load_model\s*\(", src)
    if not match:
        return src

    # Ищем парную закрывающую скобку `)` списка аргументов
    idx = match.end() - 1
    depth = 0
    n = len(src)
    while idx < n:
        ch = src[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        idx += 1

    # Ищем открывающую скобку `{` тела метода после `)`
    brace_idx = src.find("{", idx)
    if brace_idx == -1:
        return src

    return (
        src[: brace_idx + 1]
        + "\n        LLamaMTPHelper.installNativeLogCapture()"
        + src[brace_idx + 1 :]
    )


def patch_all_swift_files(core_sources_dir: str):
    """Перехватывает логи llama.cpp в LLaMa.swift и заменяет throw ModelError.modelLoadError во всех файлах llmfarm_core."""
    for swift_file in glob.glob(os.path.join(core_sources_dir, "*.swift")):
        fname = os.path.basename(swift_file)
        if fname == "LLamaMTPHelper.swift":
            continue

        with open(swift_file, "r", encoding="utf-8") as f:
            src = f.read()

        original = src

        # 1. В LLaMa.swift подключаем перехват логов llama_log_set и MTP-помощник
        if fname == "LLaMa.swift":
            src = insert_log_capture_in_llama_swift(src)

            if "public var mtpHelper:" not in src:
                src = re.sub(
                    r"(public\s+var\s+model\s*:\s*OpaquePointer\?)",
                    r"\1\n    public var mtpHelper: LLamaMTPHelper?",
                    src,
                    count=1,
                )
            if "self.mtpHelper = LLamaMTPHelper" not in src:
                src = re.sub(
                    r"(self\.context\s*=\s*llama_init_from_model\([^\n]+\))",
                    r"\1\n        self.mtpHelper = LLamaMTPHelper(modelPath: path, llamaModel: self.model, llamaContext: self.context)",
                    src,
                    count=1,
                )

        # 2. Заменяем throw ModelError.modelLoadError на ошибку с реальным логом llama.cpp
        src = re.sub(
            r"throw\s+ModelError\.modelLoadError",
            r'throw LLamaMTPHelper.buildLoadError(fallback: "modelLoadError in ' + fname + '")',
            src,
        )

        if src != original:
            with open(swift_file, "w", encoding="utf-8") as f:
                f.write(src)
            print(f"[MTP Patch] Пропатчен файл: {swift_file}")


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

    patch_all_swift_files(core_sources_dir)


if __name__ == "__main__":
    inject_mtp_into_llmfarm_core()
