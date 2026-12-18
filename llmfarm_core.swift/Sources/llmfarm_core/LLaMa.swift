//
//  LLaMa.swift
//  LLMFarm
//

import Foundation
import Darwin
import llama

private final class ProgressCallbackBox {
    let callback: (Float) -> Bool
    init(_ callback: @escaping (Float) -> Bool) {
        self.callback = callback
    }
}

public enum LLaMaError: LocalizedError {
    case modelLoadFailed(String)
    case contextInitFailed

    public var errorDescription: String? {
        switch self {
        case .modelLoadFailed(let msg): return msg
        case .contextInitFailed: return "Failed to allocate llama_context"
        }
    }
}

public final class LLaMa {
    public var model: OpaquePointer? = nil
    public var context: OpaquePointer? = nil
    public var vocab: OpaquePointer? = nil

    // Speculative decoding (Draft model / Native MTP)
    public var draftModel: OpaquePointer? = nil
    public var draftContext: OpaquePointer? = nil
    public var draftVocab: OpaquePointer? = nil
    public var nPastDraft: Int32 = 0
    public private(set) var hasNativeMTPLayers: Bool = false
    public private(set) var nativeMTPHeadCount: Int32 = 0

    public var isDraftMTPActive: Bool {
        if draftContext != nil && contextParams.draft_n_max > 0 {
            return true
        }
        return contextParams.enable_native_mtp && hasNativeMTPLayers && contextParams.use_mtp && contextParams.draft_n_max > 0
    }

    public var speculativeModeDescription: String {
        if draftContext != nil && contextParams.draft_n_max > 0 {
            return "draft-model"
        }
        if contextParams.enable_native_mtp && hasNativeMTPLayers && contextParams.use_mtp && contextParams.draft_n_max > 0 {
            return "native-mtp"
        }
        return "off"
    }

    public var modelPath: String
    public var contextParams: ModelContextParams
    public var sampleParams: ModelSampleParams

    public var nPast: Int32 = 0
    public var skipTokens: Set<llama_token> = []

    /// Последняя диагностическая ошибка инференса / llama_decode для передачи в AIChatModel и JSON-лог
    public private(set) var lastError: String? = nil

    /// Подпись для сохранения системного KV-префикса на первом ходе (до декодирования сообщений пользователя)
    public var pendingPrefixSnapshotSignature: String = ""

    public var modelLoadProgressCallback: ((Float) -> Bool)? = nil
    public var modelLoadCompleteCallback: ((String) -> Void)? = nil
    public var evalCallback: ((Int) -> Bool)? = nil

    private var loadedLoraAdapters: [OpaquePointer] = []
    private var utf8CarryBuffer: [UInt8] = []
    private var lastAppliedSystemPrompt: String = ""
    private var activePrefixCacheSignature: String = ""
    /// Точные позиции начала каждого хода в KV-кэше для сдвига контекста без разрезания сообщений пополам
    private var turnStartPositions: [Int32] = []
    private let contextLock = NSRecursiveLock()

    private static var backendInitialized: Bool = false
    private static let backendLock = NSLock()

    public init(modelPath: String, contextParams: ModelContextParams = ModelContextParams()) {
        self.modelPath = modelPath
        self.contextParams = contextParams
        self.sampleParams = ModelSampleParams()
    }

    deinit {
        unload()
    }

    private func setLastError(_ message: String?) {
        contextLock.lock()
        defer { contextLock.unlock() }
        lastError = message
    }

    public func clearLastError() {
        setLastError(nil)
    }

    private func formatDecodeError(
        stage: String,
        status: Int32,
        pos: Int32,
        chunkSize: Int,
        nCtx: UInt32
    ) -> String {
        let modelName = URL(fileURLWithPath: modelPath).lastPathComponent
        return "llama_decode_failed(\(stage)): status=\(status), pos=\(pos), chunk=\(chunkSize), nCtx=\(nCtx), model=\(modelName)"
    }

    public static func ensureBackendInitialized() {
        backendLock.lock()
        defer { backendLock.unlock() }
        if !backendInitialized {
            ggml_backend_load_all()
            llama_backend_init()
            backendInitialized = true
        }
    }

    public static func warmUpBackendInBackground() {
        DispatchQueue.global(qos: .utility).async {
            ensureBackendInitialized()
        }
    }

    public func unload() {
        contextLock.lock()
        defer { contextLock.unlock() }

        for adapter in loadedLoraAdapters {
            llama_adapter_lora_free(adapter)
        }
        loadedLoraAdapters.removeAll()

        if let dCtx = draftContext {
            llama_free(dCtx)
            draftContext = nil
        }
        if let dMdl = draftModel {
            llama_model_free(dMdl)
            draftModel = nil
        }
        draftVocab = nil
        nPastDraft = 0
        hasNativeMTPLayers = false
        nativeMTPHeadCount = 0

        if let ctx = context {
            llama_free(ctx)
            context = nil
        }
        if let mdl = model {
            llama_model_free(mdl)
            model = nil
        }
        vocab = nil
        nPast = 0
        lastAppliedSystemPrompt = ""
        pendingPrefixSnapshotSignature = ""
        turnStartPositions.removeAll()
        utf8CarryBuffer.removeAll(keepingCapacity: true)
    }

    public func rewindContext(toPos targetPos: Int32) {
        contextLock.lock()
        defer { contextLock.unlock() }

        utf8CarryBuffer.removeAll(keepingCapacity: true)
        let clampedPos = max(0, min(targetPos, nPast))
        if clampedPos == 0 {
            if let ctx = context {
                let mem = llama_get_memory(ctx)
                llama_memory_clear(mem, true)
            }
            nPast = 0
            lastAppliedSystemPrompt = ""
            turnStartPositions.removeAll()
            if let dCtx = draftContext {
                let dMem = llama_get_memory(dCtx)
                llama_memory_clear(dMem, true)
            }
            nPastDraft = 0
            return
        }

        guard clampedPos < nPast else { return }
        if let ctx = context {
            let mem = llama_get_memory(ctx)
            _ = llama_memory_seq_rm(mem, 0, clampedPos, nPast)
        }
        nPast = clampedPos
        turnStartPositions.removeAll { $0 >= clampedPos }
        if let dCtx = draftContext {
            let dMem = llama_get_memory(dCtx)
            if clampedPos < nPastDraft {
                _ = llama_memory_seq_rm(dMem, 0, clampedPos, nPastDraft)
                nPastDraft = clampedPos
            }
        }
    }

    private func resolveGGMLCacheType(_ str: String) -> ggml_type {
        switch str.uppercased() {
        case "F16":
            return GGML_TYPE_F16
        case "Q4_0":
            return GGML_TYPE_Q4_0
        case "Q8_0":
            return GGML_TYPE_Q8_0
        default:
            return GGML_TYPE_Q8_0
        }
    }

    private func physicalPerformanceCoreCount() -> Int {
        var perfCores: Int32 = 0
        var size = MemoryLayout<Int32>.size
        if sysctlbyname("hw.perflevel0.physicalcpu", &perfCores, &size, nil, 0) == 0 && perfCores > 0 {
            return Int(perfCores)
        }
        let total = ProcessInfo.processInfo.activeProcessorCount
        return max(2, min(total / 2, 4))
    }

    private func optimalDecodeThreadCount() -> Int32 {
        if contextParams.numberOfThreads > 0 {
            return contextParams.numberOfThreads
        }
        let perfCores = physicalPerformanceCoreCount()
        return Int32(max(2, min(perfCores, 4)))
    }

    private func optimalBatchThreadCount() -> Int32 {
        if contextParams.numberOfThreads > 0 {
            return contextParams.numberOfThreads
        }
        let cores = ProcessInfo.processInfo.activeProcessorCount
        return Int32(max(2, min(cores - 1, 6)))
    }

    private func resolveLoadMode() -> llama_load_mode {
        #if os(iOS)
        return contextParams.mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE
        #else
        if contextParams.mmap && contextParams.mlock {
            return LLAMA_LOAD_MODE_MMAP_MLOCK
        } else if contextParams.mlock {
            return LLAMA_LOAD_MODE_MLOCK
        } else if contextParams.mmap {
            return LLAMA_LOAD_MODE_MMAP
        } else {
            return LLAMA_LOAD_MODE_NONE
        }
        #endif
    }

    private func detectNativeMTPInLoadedModel(_ mdl: OpaquePointer) -> (supported: Bool, heads: Int32) {
        let metaCount = llama_model_meta_count(mdl)
        var keyBuf = [CChar](repeating: 0, count: 256)
        var valBuf = [CChar](repeating: 0, count: 256)
        var foundHeads: Int32 = 0
        var hasMTPKey = false

        for i in 0..<metaCount {
            if llama_model_meta_key_by_index(mdl, i, &keyBuf, keyBuf.count) > 0 {
                let key = String(cString: keyBuf).lowercased()
                if key.contains("nextn_predict_layers") || key.contains("num_nextn_predict_layers") || key.contains("mtp") {
                    hasMTPKey = true
                    if llama_model_meta_val_str_by_index(mdl, i, &valBuf, valBuf.count) > 0 {
                        let val = String(cString: valBuf).trimmingCharacters(in: .whitespacesAndNewlines)
                        if let layers = Int32(val), layers > 0 {
                            foundHeads = max(foundHeads, layers)
                        }
                    }
                }
            }
        }

        if hasMTPKey {
            return (true, foundHeads > 0 ? foundHeads : 1)
        }

        let lowerPath = modelPath.lowercased()
        if lowerPath.contains("-mtp") || lowerPath.contains("_mtp") || lowerPath.contains(".mtp") {
            return (true, 1)
        }

        return (false, 0)
    }

    private func resolveDraftModelFullPath() -> String? {
        guard contextParams.use_mtp else {
            return nil
        }

        if let raw = contextParams.draft_model_path, !raw.isEmpty {
            if FileManager.default.fileExists(atPath: raw) {
                return raw
            }
            if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                let candidate = docs.appendingPathComponent("models").appendingPathComponent(raw).path
                if FileManager.default.fileExists(atPath: candidate) {
                    return candidate
                }
            }
        }

        guard ProcessInfo.processInfo.physicalMemory >= 10_500_000_000 else {
            return nil
        }
        let mainURL = URL(fileURLWithPath: modelPath)
        let mainLower = mainURL.lastPathComponent.lowercased()
        let folderURL = mainURL.deletingLastPathComponent()
        let sizeMarkers = ["0.5b", "0.6b", "1b", "1.5b", "draft"]
        guard !sizeMarkers.contains(where: { mainLower.contains($0) }),
              let files = try? FileManager.default.contentsOfDirectory(atPath: folderURL.path) else {
            return nil
        }
        let families = ["qwen3", "qwen2.5", "qwen2", "llama-3", "llama3", "gemma-3", "gemma4", "gemma3", "deepseek"]
        let family = families.first { mainLower.contains($0) }

        let match = files.sorted().first { item in
            let lower = item.lowercased()
            guard lower.hasSuffix(".gguf"),
                  lower != mainLower,
                  !lower.contains("mmproj"),
                  sizeMarkers.contains(where: { lower.contains($0) }) else {
                return false
            }
            return family == nil || lower.contains(family!)
        }
        return match.map { folderURL.appendingPathComponent($0).path }
    }

    private func loadDraftModelIfConfigured() {
        guard let draftPath = resolveDraftModelFullPath() else { return }

        var dmparams = llama_model_default_params()
        dmparams.n_gpu_layers = contextParams.use_metal ? contextParams.n_gpu_layers : 0
        dmparams.load_mode = resolveLoadMode()

        guard let loadedDraft = llama_model_load_from_file(draftPath, dmparams) else {
            return
        }

        let loadedDraftVocab = llama_model_get_vocab(loadedDraft)
        if let mainVocab = self.vocab, let dVocab = loadedDraftVocab {
            let mainVocabSize = llama_vocab_n_tokens(mainVocab)
            let draftVocabSize = llama_vocab_n_tokens(dVocab)
            if mainVocabSize != draftVocabSize {
                llama_model_free(loadedDraft)
                return
            }
        }

        var dcparams = llama_context_default_params()
        let decodeThreads = optimalDecodeThreadCount()
        let batchThreads = optimalBatchThreadCount()
        dcparams.n_ctx = UInt32(max(contextParams.context, 512))
        dcparams.n_batch = UInt32(max(contextParams.n_batch, 32))
        dcparams.n_ubatch = UInt32(max(min(contextParams.n_ubatch, 256), 32))
        dcparams.n_threads = decodeThreads
        dcparams.n_threads_batch = batchThreads
        dcparams.flash_attn_type = contextParams.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED
        dcparams.type_k = GGML_TYPE_Q8_0
        dcparams.type_v = GGML_TYPE_Q8_0

        guard let loadedDraftCtx = llama_init_from_model(loadedDraft, dcparams) else {
            llama_model_free(loadedDraft)
            return
        }

        self.draftModel = loadedDraft
        self.draftContext = loadedDraftCtx
        self.draftVocab = loadedDraftVocab
        self.nPastDraft = 0
    }

    public func loadModelSync() throws {
        Self.ensureBackendInitialized()
        unload()
        clearLastError()

        var mparams = llama_model_default_params()
        mparams.n_gpu_layers = contextParams.use_metal ? contextParams.n_gpu_layers : 0
        mparams.load_mode = resolveLoadMode()
        mparams.load_mtp = contextParams.use_mtp

        var progressBoxPtr: UnsafeMutableRawPointer? = nil
        if let cb = modelLoadProgressCallback {
            let box = ProgressCallbackBox(cb)
            progressBoxPtr = Unmanaged.passRetained(box).toOpaque()
            mparams.progress_callback = { progress, userData -> Bool in
                guard let userData = userData else { return true }
                let box = Unmanaged<ProgressCallbackBox>.fromOpaque(userData).takeUnretainedValue()
                return box.callback(progress)
            }
            mparams.progress_callback_user_data = progressBoxPtr
        }

        defer {
            if let ptr = progressBoxPtr {
                Unmanaged<ProgressCallbackBox>.fromOpaque(ptr).release()
            }
        }

        guard let loadedModel = llama_model_load_from_file(modelPath, mparams) else {
            let errMsg = "Failed to load GGUF model at \(modelPath)"
            setLastError(errMsg)
            modelLoadCompleteCallback?(errMsg)
            throw LLaMaError.modelLoadFailed(errMsg)
        }
        self.model = loadedModel
        self.vocab = llama_model_get_vocab(loadedModel)

        let mtpInfo = detectNativeMTPInLoadedModel(loadedModel)
        self.hasNativeMTPLayers = mtpInfo.supported && contextParams.use_mtp
        self.nativeMTPHeadCount = self.hasNativeMTPLayers ? mtpInfo.heads : 0

        var cparams = llama_context_default_params()
        let decodeThreads = optimalDecodeThreadCount()
        let batchThreads = optimalBatchThreadCount()
        cparams.n_ctx = UInt32(max(contextParams.context, 512))
        cparams.n_batch = UInt32(max(contextParams.n_batch, 32))
        #if os(iOS)
        let resolvedUbatch = min(contextParams.n_ubatch, 256)
        #else
        let resolvedUbatch = contextParams.n_ubatch
        #endif
        cparams.n_ubatch = UInt32(max(resolvedUbatch, 32))
        cparams.n_threads = decodeThreads
        cparams.n_threads_batch = batchThreads
        cparams.flash_attn_type = contextParams.flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED

        let cacheType = resolveGGMLCacheType(contextParams.kv_cache_type)
        cparams.type_k = cacheType
        cparams.type_v = cacheType

        guard let loadedCtx = llama_init_from_model(loadedModel, cparams) else {
            llama_model_free(loadedModel)
            self.model = nil
            let errMsg = "Failed to allocate llama_context"
            setLastError(errMsg)
            modelLoadCompleteCallback?(errMsg)
            throw LLaMaError.contextInitFailed
        }
        self.context = loadedCtx
        self.nPast = 0
        self.turnStartPositions.removeAll()

        loadDraftModelIfConfigured()
        applyLoraAdapters()
        restoreStateIfNeeded()

        modelLoadCompleteCallback?("[Done]")
    }

    public func loadModel() {
        _ = try? loadModelSync()
    }

    private func applyLoraAdapters() {
        guard let mdl = model, let ctx = context, !contextParams.lora_adapters.isEmpty else { return }

        var adaptersToApply: [OpaquePointer?] = []
        var scales: [Float] = []

        for item in contextParams.lora_adapters {
            guard let path = item["adapter"] as? String ?? item["path"] as? String,
                  FileManager.default.fileExists(atPath: path) else { continue }
            let scale = (item["scale"] as? Float) ?? Float((item["scale"] as? Double) ?? 1.0)
            if let adapter = llama_adapter_lora_init(mdl, path) {
                loadedLoraAdapters.append(adapter)
                adaptersToApply.append(adapter)
                scales.append(scale)
            }
        }

        if !adaptersToApply.isEmpty {
            adaptersToApply.withUnsafeMutableBufferPointer { adaptersBuf in
                scales.withUnsafeMutableBufferPointer { scalesBuf in
                    _ = llama_set_adapters_lora(
                        ctx,
                        adaptersBuf.baseAddress,
                        adaptersBuf.count,
                        scalesBuf.baseAddress
                    )
                }
            }
        }
    }

    // MARK: - Версионированный NVMe KV-кэш (защита при обновлении llama.xcframework)

    private var sanitizedCoreVersion: String {
        let raw = contextParams.core_version.trimmingCharacters(in: .whitespacesAndNewlines)
        return (raw.isEmpty ? ModelContextParams.currentCoreVersion : raw)
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
    }

    private func versionedStateDumpPath() -> String {
        guard !contextParams.state_dump_path.isEmpty else { return "" }
        let url = URL(fileURLWithPath: contextParams.state_dump_path)
        let ext = url.pathExtension
        let base = url.deletingPathExtension().lastPathComponent
        let dir = url.deletingLastPathComponent()
        let filename = ext.isEmpty
            ? "\(base)_\(sanitizedCoreVersion)"
            : "\(base)_\(sanitizedCoreVersion).\(ext)"
        return dir.appendingPathComponent(filename).path
    }

    public func save_state() {
        contextLock.lock()
        defer { contextLock.unlock() }

        let targetPath = versionedStateDumpPath()
        guard contextParams.save_load_state,
              !targetPath.isEmpty,
              let ctx = context,
              nPast > 0 else { return }

        let dirURL = URL(fileURLWithPath: targetPath).deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)

        var dummyTokens: [llama_token] = [0]
        _ = llama_state_save_file(ctx, targetPath, &dummyTokens, 0)
    }

    private func restoreStateIfNeeded() {
        contextLock.lock()
        defer { contextLock.unlock() }

        let targetPath = versionedStateDumpPath()
        guard contextParams.save_load_state,
              !targetPath.isEmpty,
              FileManager.default.fileExists(atPath: targetPath),
              let ctx = context else { return }

        var tokensOut = [llama_token](repeating: 0, count: Int(contextParams.context))
        var nTokenCountOut: Int = 0
        let ok = llama_state_load_file(
            ctx,
            targetPath,
            &tokensOut,
            tokensOut.count,
            &nTokenCountOut
        )
        if ok && nTokenCountOut > 0 {
            self.nPast = Int32(nTokenCountOut)
            self.turnStartPositions = [0, self.nPast]
        }
    }

    private func prefixSnapshotURL(for signature: String) -> URL? {
        guard !signature.isEmpty,
              let cachesDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else {
            return nil
        }
        let dir = cachesDir.appendingPathComponent("LLMFarmPrefixCache", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let modelTag = URL(fileURLWithPath: modelPath).deletingPathExtension().lastPathComponent
        let safeName = "\(modelTag)_\(sanitizedCoreVersion)_sys_\(signature).kvbin"
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
        return dir.appendingPathComponent(safeName)
    }

    @discardableResult
    public func restorePrefixSnapshot(signature: String, systemPrompt: String) -> Bool {
        contextLock.lock()
        defer { contextLock.unlock() }

        guard nPast == 0,
              let ctx = context,
              let fileURL = prefixSnapshotURL(for: signature),
              FileManager.default.fileExists(atPath: fileURL.path) else {
            return false
        }

        var tokensOut = [llama_token](repeating: 0, count: Int(contextParams.context))
        var nTokenCountOut: Int = 0
        let ok = llama_state_load_file(
            ctx,
            fileURL.path,
            &tokensOut,
            tokensOut.count,
            &nTokenCountOut
        )
        if ok && nTokenCountOut > 0 && Int32(nTokenCountOut) < Int32(contextParams.context) - 256 {
            self.nPast = Int32(nTokenCountOut)
            self.turnStartPositions = [0, self.nPast]
            self.lastAppliedSystemPrompt = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
            self.activePrefixCacheSignature = signature
            return true
        }
        return false
    }

    public func savePrefixSnapshot(signature: String) {
        contextLock.lock()
        defer { contextLock.unlock() }

        guard activePrefixCacheSignature != signature,
              let ctx = context,
              nPast >= 16,
              nPast <= Int32(contextParams.context) / 2,
              let fileURL = prefixSnapshotURL(for: signature) else {
            return
        }

        var dummyTokens: [llama_token] = [0]
        if llama_state_save_file(ctx, fileURL.path, &dummyTokens, 0) {
            activePrefixCacheSignature = signature
            pruneOldPrefixSnapshots(keepingMax: 6)
        }
    }

    private func pruneOldPrefixSnapshots(keepingMax: Int) {
        guard let cachesDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return }
        let dir = cachesDir.appendingPathComponent("LLMFarmPrefixCache", isDirectory: true)
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: [.skipsHiddenFiles]
        ) else { return }

        let currentCoreMarker = "_\(sanitizedCoreVersion)_sys_"
        var validItems: [URL] = []
        for item in items {
            if !item.lastPathComponent.contains(currentCoreMarker) {
                try? FileManager.default.removeItem(at: item)
            } else {
                validItems.append(item)
            }
        }

        guard validItems.count > keepingMax else { return }
        let sorted = validItems.sorted { a, b in
            let dA = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let dB = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return dA > dB
        }
        for stale in sorted.dropFirst(keepingMax) {
            try? FileManager.default.removeItem(at: stale)
        }
    }

    public func parse_skip_tokens() {
        skipTokens.removeAll()
        guard vocab != nil else { return }

        var rawItems = contextParams.skip_tokens
        if !contextParams.skip_tokens_str.isEmpty {
            let split = contextParams.skip_tokens_str
                .components(separatedBy: ",")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            rawItems.append(contentsOf: split)
        }

        for item in rawItems {
            if let numericId = Int32(item) {
                skipTokens.insert(numericId)
            } else {
                let toks = tokenize(text: item, addBos: false, parseSpecial: true)
                if toks.count == 1 {
                    skipTokens.insert(toks[0])
                }
            }
        }
    }

    public func tokenize(text: String, addBos: Bool, parseSpecial: Bool) -> [llama_token] {
        guard let vocab = vocab else { return [] }
        let utf8Count = text.utf8.count
        let maxTokens = utf8Count + (addBos ? 2 : 1)
        var tokens = [llama_token](repeating: 0, count: max(maxTokens, 8))

        let nTokens = text.withCString { cStr in
            llama_tokenize(
                vocab,
                cStr,
                Int32(utf8Count),
                &tokens,
                Int32(tokens.count),
                addBos,
                parseSpecial
            )
        }

        if nTokens < 0 {
            let needed = Int(-nTokens)
            tokens = [llama_token](repeating: 0, count: needed)
            let retry = text.withCString { cStr in
                llama_tokenize(
                    vocab,
                    cStr,
                    Int32(utf8Count),
                    &tokens,
                    Int32(tokens.count),
                    addBos,
                    parseSpecial
                )
            }
            return retry > 0 ? Array(tokens.prefix(Int(retry))) : []
        }

        return Array(tokens.prefix(Int(nTokens)))
    }

    public func tokenToString(_ token: llama_token) -> String {
        guard let vocab = vocab else { return "" }
        var buf = [CChar](repeating: 0, count: 64)
        let renderSpecial = contextParams.parse_special_tokens
        let len = llama_token_to_piece(vocab, token, &buf, Int32(buf.count), 0, renderSpecial)

        var bytes: [UInt8] = []
        if len < 0 {
            let needed = Int(-len)
            var bigBuf = [CChar](repeating: 0, count: needed + 1)
            let retry = llama_token_to_piece(vocab, token, &bigBuf, Int32(bigBuf.count), 0, renderSpecial)
            if retry > 0 {
                bytes = bigBuf.prefix(Int(retry)).map { UInt8(bitPattern: $0) }
            }
        } else if len > 0 {
            bytes = buf.prefix(Int(len)).map { UInt8(bitPattern: $0) }
        }

        utf8CarryBuffer.append(contentsOf: bytes)
        if let decoded = String(bytes: utf8CarryBuffer, encoding: .utf8) {
            utf8CarryBuffer.removeAll(keepingCapacity: true)
            return decoded
        }
        if utf8CarryBuffer.count > 6 {
            let lossy = String(decoding: utf8CarryBuffer, as: UTF8.self)
            utf8CarryBuffer.removeAll(keepingCapacity: true)
            return lossy
        }
        return ""
    }

    public func formatPrompt(userPrompt: String, systemPrompt: String?) -> String {
        if contextParams.auto_chat_template, let mdl = model {
            if let tmplPtr = llama_model_chat_template(mdl, nil) {
                var cMessages: [llama_chat_message] = []
                var allocatedStrings: [UnsafeMutablePointer<CChar>] = []
                defer {
                    for ptr in allocatedStrings { free(ptr) }
                }

                func makeCString(_ str: String) -> UnsafePointer<CChar> {
                    let dup = strdup(str)!
                    allocatedStrings.append(dup)
                    return UnsafePointer(dup)
                }

                if nPast == 0, let sys = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines), !sys.isEmpty {
                    lastAppliedSystemPrompt = sys
                    cMessages.append(llama_chat_message(
                        role: makeCString("system"),
                        content: makeCString(sys)
                    ))
                } else if nPast > 0,
                          let sys = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines),
                          !sys.isEmpty,
                          sys != lastAppliedSystemPrompt {
                    lastAppliedSystemPrompt = sys
                    cMessages.append(llama_chat_message(
                        role: makeCString("system"),
                        content: makeCString(sys)
                    ))
                }
                cMessages.append(llama_chat_message(
                    role: makeCString("user"),
                    content: makeCString(userPrompt)
                ))

                let initialCap = max(2048, (userPrompt.utf8.count + (systemPrompt?.utf8.count ?? 0)) * 2 + 512)
                var outBuf = [CChar](repeating: 0, count: initialCap)
                let written = cMessages.withUnsafeBufferPointer { msgBuf in
                    llama_chat_apply_template(
                        tmplPtr,
                        msgBuf.baseAddress,
                        msgBuf.count,
                        true,
                        &outBuf,
                        Int32(outBuf.count)
                    )
                }

                if written > 0 {
                    if Int(written) >= outBuf.count {
                        outBuf = [CChar](repeating: 0, count: Int(written) + 32)
                        let retry = cMessages.withUnsafeBufferPointer { msgBuf in
                            llama_chat_apply_template(
                                tmplPtr,
                                msgBuf.baseAddress,
                                msgBuf.count,
                                true,
                                &outBuf,
                                Int32(outBuf.count)
                            )
                        }
                        if retry > 0 {
                            return String(cString: outBuf)
                        }
                    } else {
                        return String(cString: outBuf)
                    }
                }
            }
        }

        var formatted = contextParams.prompt_format
        if formatted.isEmpty {
            formatted = "{{prompt}}"
        }

        if let sys = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines), !sys.isEmpty {
            if formatted.contains("{{system_prompt}}") {
                if nPast == 0 || sys != lastAppliedSystemPrompt {
                    formatted = formatted.replacingOccurrences(of: "{{system_prompt}}", with: sys)
                    lastAppliedSystemPrompt = sys
                } else {
                    formatted = formatted.replacingOccurrences(of: "{{system_prompt}}", with: "")
                }
                formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: userPrompt)
            } else if formatted.contains("<|im_start|>user") {
                formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: userPrompt)
                if nPast == 0 || sys != lastAppliedSystemPrompt {
                    lastAppliedSystemPrompt = sys
                    let cleanTail = formatted.hasPrefix("\n") ? String(formatted.dropFirst()) : formatted
                    formatted = "<|im_start|>system\n\(sys)<|im_end|>\n\(cleanTail)"
                }
            } else if formatted.contains("<|start_header_id|>user<|end_header_id|>") {
                formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: userPrompt)
                if nPast == 0 || sys != lastAppliedSystemPrompt {
                    lastAppliedSystemPrompt = sys
                    let sysBlock = "<|start_header_id|>system<|end_header_id|>\n\n\(sys)<|eot_id|>"
                    if formatted.hasPrefix("<|begin_of_text|>") {
                        let tail = String(formatted.dropFirst("<|begin_of_text|>".count))
                        formatted = "<|begin_of_text|>\(sysBlock)\(tail)"
                    } else {
                        formatted = "\(sysBlock)\(formatted)"
                    }
                }
            } else if formatted.contains("<｜User｜>") || formatted.contains("<|User|>") {
                let effectiveUser = (nPast == 0 || sys != lastAppliedSystemPrompt)
                    ? "\(sys)\n\n\(userPrompt)"
                    : userPrompt
                lastAppliedSystemPrompt = sys
                formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: effectiveUser)
            } else if nPast == 0 || sys != lastAppliedSystemPrompt {
                lastAppliedSystemPrompt = sys
                formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: userPrompt)
                formatted = sys + "\n" + formatted
            } else {
                formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: userPrompt)
            }
        } else {
            formatted = formatted.replacingOccurrences(of: "{{system_prompt}}", with: "")
            formatted = formatted.replacingOccurrences(of: "{{prompt}}", with: userPrompt)
        }

        return formatted
    }

    private func buildSamplerChain() -> UnsafeMutablePointer<llama_sampler>? {
        let sparams = llama_sampler_chain_default_params()
        guard let chain = llama_sampler_chain_init(sparams) else { return nil }

        if let v = vocab {
            var resolvedGrammar: String? = nil
            if let inlineGrammar = contextParams.grammar_str, !inlineGrammar.isEmpty {
                resolvedGrammar = inlineGrammar
            } else if let grammarPath = contextParams.grammar_path,
                      !grammarPath.isEmpty,
                      let fileGrammar = try? String(contentsOfFile: grammarPath, encoding: .utf8),
                      !fileGrammar.isEmpty {
                resolvedGrammar = fileGrammar
            }
            if let grammarStr = resolvedGrammar,
               let grammarSampler = llama_sampler_init_grammar(v, grammarStr, "root") {
                llama_sampler_chain_add(chain, grammarSampler)
            }
        }

        if let v = vocab,
           (sampleParams.repeat_penalty != 1.0 || sampleParams.frequency_penalty != 0.0 || sampleParams.presence_penalty != 0.0) {
            let nVocab = llama_vocab_n_tokens(v)
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_penalties(
                    nVocab,
                    sampleParams.repeat_last_n,
                    sampleParams.repeat_penalty,
                    sampleParams.frequency_penalty,
                    sampleParams.presence_penalty
                )
            )
        }

        if sampleParams.temp <= 0.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy())
            return chain
        }

        if sampleParams.mirostat == 1, let v = vocab {
            let nVocab = llama_vocab_n_tokens(v)
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_mirostat(
                    nVocab,
                    sampleParams.seed,
                    sampleParams.mirostat_tau,
                    sampleParams.mirostat_eta,
                    100
                )
            )
            return chain
        } else if sampleParams.mirostat == 2 {
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_mirostat_v2(
                    sampleParams.seed,
                    sampleParams.mirostat_tau,
                    sampleParams.mirostat_eta
                )
            )
            return chain
        }

        if sampleParams.top_k > 0 {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(sampleParams.top_k))
        }
        if sampleParams.typical_p < 1.0 && sampleParams.typical_p > 0.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_typical(sampleParams.typical_p, 1))
        }
        if sampleParams.top_p < 1.0 && sampleParams.top_p > 0.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(sampleParams.top_p, 1))
        }
        if sampleParams.min_p > 0.0 && sampleParams.min_p < 1.0 {
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(sampleParams.min_p, 1))
        }

        llama_sampler_chain_add(chain, llama_sampler_init_temp(sampleParams.temp))
        llama_sampler_chain_add(chain, llama_sampler_init_dist(sampleParams.seed))
        return chain
    }

    public func generateStructuredJSON(
        prompt: String,
        systemPrompt: String?,
        gbnfGrammar: String,
        maxTokens: Int32 = 256,
        shouldExit: @escaping () -> Bool,
        onComplete: @escaping (String) -> Void
    ) {
        let prevGrammar = contextParams.grammar_str
        let prevTemp = sampleParams.temp
        contextParams.grammar_str = gbnfGrammar
        sampleParams.temp = min(prevTemp, 0.15)
        defer {
            contextParams.grammar_str = prevGrammar
            sampleParams.temp = prevTemp
        }

        generate(
            prompt: prompt,
            systemPrompt: systemPrompt,
            maxTokens: maxTokens,
            shouldExit: shouldExit,
            onToken: { _, _ in },
            onComplete: onComplete
        )
    }

    private func shiftContextIfNeeded(incomingTokensCount: Int32, reservedOutputTokens: Int32) {
        contextLock.lock()
        defer { contextLock.unlock() }

        guard let ctx = context else { return }
        let nCtx = Int32(llama_n_ctx(ctx))
        let desiredReserve = max(384, min(reservedOutputTokens, nCtx / 2))
        let previousNPast = nPast

        if nPast + incomingTokensCount + desiredReserve >= nCtx {
            let mem = llama_get_memory(ctx)
            let anchorEnd: Int32
            if turnStartPositions.count >= 2 && turnStartPositions[1] > 0 && turnStartPositions[1] <= nPast / 3 {
                anchorEnd = turnStartPositions[1]
            } else {
                anchorEnd = min(256, nPast / 4)
            }

            let targetDiscard = max(incomingTokensCount + desiredReserve, (nPast - anchorEnd) / 2)
            let rawCutEnd = anchorEnd + targetDiscard
            let snappedCutEnd = turnStartPositions.first(where: { $0 >= rawCutEnd && $0 < nPast }) ?? rawCutEnd
            let actualDiscard = snappedCutEnd - anchorEnd

            if actualDiscard > 0 && snappedCutEnd < nPast {
                _ = llama_memory_seq_rm(mem, 0, anchorEnd, snappedCutEnd)
                llama_memory_seq_add(mem, 0, snappedCutEnd, nPast, -actualDiscard)
                nPast -= actualDiscard
                turnStartPositions = turnStartPositions.compactMap { pos in
                    if pos <= anchorEnd { return pos }
                    if pos >= snappedCutEnd { return pos - actualDiscard }
                    return nil
                }
                lastAppliedSystemPrompt = ""

                if let dCtx = draftContext {
                    let dMem = llama_get_memory(dCtx)
                    let dCtxLen = Int32(llama_n_ctx(dCtx))
                    if nPastDraft == previousNPast && nPastDraft - actualDiscard + incomingTokensCount + desiredReserve < dCtxLen {
                        _ = llama_memory_seq_rm(dMem, 0, anchorEnd, snappedCutEnd)
                        llama_memory_seq_add(dMem, 0, snappedCutEnd, nPastDraft, -actualDiscard)
                        nPastDraft -= actualDiscard
                    } else {
                        llama_memory_clear(dMem, true)
                        nPastDraft = 0
                    }
                }
            } else {
                llama_memory_clear(mem, true)
                nPast = 0
                turnStartPositions.removeAll()
                lastAppliedSystemPrompt = ""

                if let dCtx = draftContext {
                    let dMem = llama_get_memory(dCtx)
                    llama_memory_clear(dMem, true)
                    nPastDraft = 0
                }
            }
        } else if let dCtx = draftContext {
            let dCtxLen = Int32(llama_n_ctx(dCtx))
            if nPastDraft + incomingTokensCount + desiredReserve >= dCtxLen {
                let dMem = llama_get_memory(dCtx)
                llama_memory_clear(dMem, true)
                nPastDraft = 0
            }
        }
    }

    private func decodeSingleTokenIntoCache(ctx: OpaquePointer, token: llama_token, pos: inout Int32, batch: inout llama_batch) {
        contextLock.lock()
        defer { contextLock.unlock() }

        guard self.context != nil || self.draftContext != nil else { return }
        let nCtx = Int32(llama_n_ctx(ctx))
        guard pos < nCtx - 2 else { return }
        batch.n_tokens = 1
        batch.token[0] = token
        batch.pos[0] = pos
        batch.n_seq_id[0] = 1
        batch.seq_id[0]![0] = 0
        batch.logits[0] = 0
        if llama_decode(ctx, batch) == 0 {
            pos += 1
        }
    }

    private func closeInterruptedAssistantTurnInCache(
        ctx: OpaquePointer,
        vocab: OpaquePointer,
        hasUnclosedThink: Bool,
        batch: inout llama_batch
    ) {
        contextLock.lock()
        defer { contextLock.unlock() }

        guard self.context != nil, nPast > 0 else { return }
        let wasDraftSynced = (draftContext != nil && nPastDraft == nPast)
        if hasUnclosedThink {
            let closeThinkTokens = tokenize(
                text: "\n</think>\n",
                addBos: false,
                parseSpecial: contextParams.parse_special_tokens
            )
            for tok in closeThinkTokens {
                decodeSingleTokenIntoCache(ctx: ctx, token: tok, pos: &nPast, batch: &batch)
                if wasDraftSynced, let dCtx = draftContext {
                    decodeSingleTokenIntoCache(ctx: dCtx, token: tok, pos: &nPastDraft, batch: &batch)
                }
            }
        }
        let eos = llama_vocab_eos(vocab)
        if eos != LLAMA_TOKEN_NULL {
            decodeSingleTokenIntoCache(ctx: ctx, token: eos, pos: &nPast, batch: &batch)
            if wasDraftSynced, let dCtx = draftContext {
                decodeSingleTokenIntoCache(ctx: dCtx, token: eos, pos: &nPastDraft, batch: &batch)
            }
        }
    }

    private func decodeTokensChunked(
        ctx: OpaquePointer,
        tokens: [llama_token],
        startPos: inout Int32,
        batch: inout llama_batch,
        batchSize: Int,
        logitsOnLastOnly: Bool,
        shouldExit: () -> Bool,
        errorMessage: inout String?
    ) -> Bool {
        var idx = 0
        while idx < tokens.count {
            if shouldExit() {
                errorMessage = "cancelled_by_should_exit"
                return false
            }
            let chunkEnd = min(idx + batchSize, tokens.count)
            let chunkLen = chunkEnd - idx
            contextLock.lock()
            guard self.context != nil else {
                contextLock.unlock()
                errorMessage = "context_nil_during_decode"
                return false
            }
            let nCtx = llama_n_ctx(ctx)
            let currentPos = startPos
            batch.n_tokens = 0
            for i in idx..<chunkEnd {
                let pos = Int(batch.n_tokens)
                batch.token[pos] = tokens[i]
                batch.pos[pos] = startPos + Int32(i - idx)
                batch.n_seq_id[pos] = 1
                batch.seq_id[pos]![0] = 0
                batch.logits[pos] = (!logitsOnLastOnly || i == tokens.count - 1) ? 1 : 0
                batch.n_tokens += 1
            }
            let decodeStatus = llama_decode(ctx, batch)
            if decodeStatus == 0 {
                startPos += Int32(chunkLen)
            }
            contextLock.unlock()

            if decodeStatus != 0 {
                let msg = formatDecodeError(
                    stage: "chunked",
                    status: decodeStatus,
                    pos: currentPos,
                    chunkSize: chunkLen,
                    nCtx: nCtx
                )
                errorMessage = msg
                setLastError(msg)
                print("[LLaMa] \(msg)")
                return false
            }
            idx = chunkEnd
        }
        return true
    }

    private func extractNativeMTPDraftTokens(
        ctx: OpaquePointer,
        vocab: OpaquePointer,
        baseLogitIndex: Int32,
        maxHeads: Int,
        minProb: Float
    ) -> [llama_token] {
        let nVocab = Int(llama_vocab_n_tokens(vocab))
        guard nVocab > 0, maxHeads > 0 else { return [] }

        var drafts: [llama_token] = []
        for head in 1...maxHeads {
            guard let logitsPtr = llama_get_logits_ith(ctx, baseLogitIndex + Int32(head)) else {
                break
            }

            var bestId: llama_token = 0
            var maxLogit: Float = -Float.infinity
            for tid in 0..<nVocab {
                let v = logitsPtr[tid]
                if v > maxLogit {
                    maxLogit = v
                    bestId = llama_token(tid)
                }
            }

            if llama_vocab_is_eog(vocab, bestId) {
                break
            }

            if minProb > 0.0 {
                var sumExp: Float = 0.0
                for tid in 0..<nVocab {
                    sumExp += expf(logitsPtr[tid] - maxLogit)
                }
                let topProb = sumExp > 0.0 ? (1.0 / sumExp) : 0.0
                if topProb < minProb {
                    break
                }
            }

            drafts.append(bestId)
        }
        return drafts
    }

    private func runNativeMTPLoop(
        ctx: OpaquePointer,
        vocab: OpaquePointer,
        sampler: UnsafeMutablePointer<llama_sampler>,
        batch: inout llama_batch,
        batchSize: Int,
        maxTokensLimit: Int32,
        promptStartsInThink: Bool,
        shouldExit: () -> Bool,
        onToken: (String, Double) -> Void,
        onComplete: (String) -> Void
    ) {
        let nCtx = Int32(llama_n_ctx(ctx))
        let maxDrafts = min(
            Int(max(contextParams.draft_n_max, 1)),
            min(Int(max(nativeMTPHeadCount, 1)), max(1, batchSize - 2))
        )
        let minDraftProb = max(0.0, min(contextParams.draft_p_min, 0.99))

        var fullResponse = ""
        var generatedTokensCount: Int32 = 0
        var hitTokenLimit = false
        var stepStart = DispatchTime.now()

        contextLock.lock()
        var curToken = llama_sampler_sample(sampler, ctx, -1)
        llama_sampler_accept(sampler, curToken)
        contextLock.unlock()
        var lastAcceptedLogitIdx: Int32 = 0

        while nPast < nCtx - Int32(maxDrafts) - 4 {
            if shouldExit() { break }
            if maxTokensLimit > 0 && generatedTokensCount >= maxTokensLimit {
                hitTokenLimit = true
                break
            }

            if llama_vocab_is_eog(vocab, curToken) {
                decodeSingleTokenIntoCache(ctx: ctx, token: curToken, pos: &nPast, batch: &batch)
                break
            }

            generatedTokensCount += 1
            if !skipTokens.contains(curToken) {
                let piece = tokenToString(curToken)
                if !piece.isEmpty {
                    let now = DispatchTime.now()
                    let dt = Double(now.uptimeNanoseconds - stepStart.uptimeNanoseconds) / 1_000_000_000.0
                    stepStart = now
                    fullResponse += piece
                    onToken(piece, dt)
                }
            }

            if shouldExit() { break }
            if maxTokensLimit > 0 && generatedTokensCount >= maxTokensLimit {
                hitTokenLimit = true
                break
            }

            contextLock.lock()
            let draftTokens = extractNativeMTPDraftTokens(
                ctx: ctx,
                vocab: vocab,
                baseLogitIndex: lastAcceptedLogitIdx,
                maxHeads: maxDrafts,
                minProb: minDraftProb
            )

            let verifyTokens = [curToken] + draftTokens
            let basePos = nPast
            batch.n_tokens = 0
            for (idx, tok) in verifyTokens.enumerated() {
                batch.token[idx] = tok
                batch.pos[idx] = basePos + Int32(idx)
                batch.n_seq_id[idx] = 1
                batch.seq_id[idx]![0] = 0
                batch.logits[idx] = 1
                batch.n_tokens += 1
            }

            let decodeStatus = llama_decode(ctx, batch)
            if decodeStatus != 0 {
                let msg = formatDecodeError(
                    stage: "native_mtp",
                    status: decodeStatus,
                    pos: basePos,
                    chunkSize: verifyTokens.count,
                    nCtx: UInt32(nCtx)
                )
                lastError = msg
                print("[LLaMa] \(msg)")
                contextLock.unlock()
                break
            }

            var nAccepted = 0
            var nextToken: llama_token = LLAMA_TOKEN_NULL
            var acceptedPieces: [(String, Double)] = []

            for i in 0..<verifyTokens.count {
                let sampled = llama_sampler_sample(sampler, ctx, Int32(i))
                llama_sampler_accept(sampler, sampled)

                if i < draftTokens.count && sampled == draftTokens[i] {
                    if maxTokensLimit > 0 && generatedTokensCount >= maxTokensLimit {
                        hitTokenLimit = true
                        break
                    }
                    nAccepted += 1
                    if llama_vocab_is_eog(vocab, sampled) {
                        nextToken = sampled
                        lastAcceptedLogitIdx = Int32(i)
                        break
                    }
                    generatedTokensCount += 1
                    if !skipTokens.contains(sampled) {
                        let piece = tokenToString(sampled)
                        if !piece.isEmpty {
                            let now = DispatchTime.now()
                            let dt = Double(now.uptimeNanoseconds - stepStart.uptimeNanoseconds) / 1_000_000_000.0
                            stepStart = now
                            fullResponse += piece
                            acceptedPieces.append((piece, dt))
                        }
                    }
                    if shouldExit() { break }
                } else {
                    nextToken = sampled
                    lastAcceptedLogitIdx = Int32(i)
                    break
                }
            }

            let validPast = basePos + Int32(nAccepted + 1)
            let decodedPast = basePos + Int32(verifyTokens.count)
            if validPast < decodedPast {
                let mem = llama_get_memory(ctx)
                _ = llama_memory_seq_rm(mem, 0, validPast, decodedPast)
            }
            nPast = validPast
            contextLock.unlock()

            for (piece, dt) in acceptedPieces {
                if shouldExit() { break }
                onToken(piece, dt)
            }

            if hitTokenLimit || nextToken == LLAMA_TOKEN_NULL {
                break
            }
            curToken = nextToken
        }

        if shouldExit() || hitTokenLimit {
            let hasUnclosedThink = (fullResponse.contains("<think>") || promptStartsInThink) && !fullResponse.contains("</think>")
            closeInterruptedAssistantTurnInCache(
                ctx: ctx,
                vocab: vocab,
                hasUnclosedThink: hasUnclosedThink,
                batch: &batch
            )
        }

        onComplete(fullResponse)
    }

    private func runSpeculativeLoop(
        ctx: OpaquePointer,
        vocab: OpaquePointer,
        dCtx: OpaquePointer,
        dVocab: OpaquePointer,
        sampler: UnsafeMutablePointer<llama_sampler>,
        batch: inout llama_batch,
        batchSize: Int,
        maxTokensLimit: Int32,
        promptStartsInThink: Bool,
        shouldExit: () -> Bool,
        onToken: (String, Double) -> Void,
        onComplete: (String) -> Void
    ) {
        let nCtx = Int32(llama_n_ctx(ctx))
        let dCtxLen = Int32(llama_n_ctx(dCtx))
        let nDraftMax = min(Int(max(contextParams.draft_n_max, 1)), max(1, batchSize - 2))
        let minDraftProb = max(0.0, min(contextParams.draft_p_min, 0.99))

        var fullResponse = ""
        var generatedTokensCount: Int32 = 0
        var hitTokenLimit = false
        var stepStart = DispatchTime.now()

        contextLock.lock()
        var curToken = llama_sampler_sample(sampler, ctx, -1)
        llama_sampler_accept(sampler, curToken)
        contextLock.unlock()

        while nPast < nCtx - Int32(nDraftMax) - 4 && nPastDraft < dCtxLen - Int32(nDraftMax) - 4 {
            if shouldExit() { break }
            if maxTokensLimit > 0 && generatedTokensCount >= maxTokensLimit {
                hitTokenLimit = true
                break
            }

            if llama_vocab_is_eog(vocab, curToken) {
                let wasSynced = (nPastDraft == nPast)
                decodeSingleTokenIntoCache(ctx: ctx, token: curToken, pos: &nPast, batch: &batch)
                if wasSynced {
                    decodeSingleTokenIntoCache(ctx: dCtx, token: curToken, pos: &nPastDraft, batch: &batch)
                }
                break
            }

            generatedTokensCount += 1
            if !skipTokens.contains(curToken) {
                let piece = tokenToString(curToken)
                if !piece.isEmpty {
                    let now = DispatchTime.now()
                    let dt = Double(now.uptimeNanoseconds - stepStart.uptimeNanoseconds) / 1_000_000_000.0
                    stepStart = now
                    fullResponse += piece
                    onToken(piece, dt)
                }
            }

            if shouldExit() { break }
            if maxTokensLimit > 0 && generatedTokensCount >= maxTokensLimit {
                hitTokenLimit = true
                break
            }

            contextLock.lock()
            let baseDraftPos = nPastDraft
            var draftTokens: [llama_token] = []
            var dLastToken = curToken

            for _ in 0..<nDraftMax {
                batch.n_tokens = 1
                batch.token[0] = dLastToken
                batch.pos[0] = nPastDraft
                batch.n_seq_id[0] = 1
                batch.seq_id[0]![0] = 0
                batch.logits[0] = 1

                let draftStatus = llama_decode(dCtx, batch)
                if draftStatus != 0 {
                    let msg = formatDecodeError(
                        stage: "draft_speculative",
                        status: draftStatus,
                        pos: nPastDraft,
                        chunkSize: 1,
                        nCtx: UInt32(dCtxLen)
                    )
                    lastError = msg
                    print("[LLaMa] \(msg)")
                    break
                }
                nPastDraft += 1

                guard let dLogits = llama_get_logits_ith(dCtx, 0) else { break }
                let dVocabSize = Int(llama_vocab_n_tokens(dVocab))
                var bestId: llama_token = 0
                var bestLogit: Float = -Float.infinity
                for tid in 0..<dVocabSize {
                    let val = dLogits[tid]
                    if val > bestLogit {
                        bestLogit = val
                        bestId = llama_token(tid)
                    }
                }

                if llama_vocab_is_eog(dVocab, bestId) { break }

                if minDraftProb > 0.0 {
                    var sumExp: Float = 0.0
                    for tid in 0..<dVocabSize {
                        sumExp += expf(dLogits[tid] - bestLogit)
                    }
                    let topProb = sumExp > 0.0 ? (1.0 / sumExp) : 0.0
                    if topProb < minDraftProb {
                        break
                    }
                }

                draftTokens.append(bestId)
                dLastToken = bestId
            }

            let verifyTokens = [curToken] + draftTokens
            let baseTargetPos = nPast
            batch.n_tokens = 0
            for (idx, tok) in verifyTokens.enumerated() {
                batch.token[idx] = tok
                batch.pos[idx] = baseTargetPos + Int32(idx)
                batch.n_seq_id[idx] = 1
                batch.seq_id[idx]![0] = 0
                batch.logits[idx] = 1
                batch.n_tokens += 1
            }

            let decodeStatus = llama_decode(ctx, batch)
            if decodeStatus != 0 {
                let msg = formatDecodeError(
                    stage: "speculative_verify",
                    status: decodeStatus,
                    pos: baseTargetPos,
                    chunkSize: verifyTokens.count,
                    nCtx: UInt32(nCtx)
                )
                lastError = msg
                print("[LLaMa] \(msg)")
                contextLock.unlock()
                break
            }

            var nAccepted = 0
            var nextTargetToken: llama_token = LLAMA_TOKEN_NULL
            var acceptedPieces: [(String, Double)] = []

            for i in 0..<verifyTokens.count {
                let sampled = llama_sampler_sample(sampler, ctx, Int32(i))
                llama_sampler_accept(sampler, sampled)

                if i < draftTokens.count && sampled == draftTokens[i] {
                    if maxTokensLimit > 0 && generatedTokensCount >= maxTokensLimit {
                        hitTokenLimit = true
                        break
                    }
                    nAccepted += 1
                    if llama_vocab_is_eog(vocab, sampled) {
                        nextTargetToken = sampled
                        break
                    }
                    generatedTokensCount += 1
                    if !skipTokens.contains(sampled) {
                        let piece = tokenToString(sampled)
                        if !piece.isEmpty {
                            let now = DispatchTime.now()
                            let dt = Double(now.uptimeNanoseconds - stepStart.uptimeNanoseconds) / 1_000_000_000.0
                            stepStart = now
                            fullResponse += piece
                            acceptedPieces.append((piece, dt))
                        }
                    }
                    if shouldExit() { break }
                } else {
                    nextTargetToken = sampled
                    break
                }
            }

            let committedCount = Int32(nAccepted + 1)
            let validTargetPast = baseTargetPos + committedCount
            let totalDecodedTargetPast = baseTargetPos + Int32(verifyTokens.count)
            if validTargetPast < totalDecodedTargetPast {
                let mem = llama_get_memory(ctx)
                _ = llama_memory_seq_rm(mem, 0, validTargetPast, totalDecodedTargetPast)
            }
            nPast = validTargetPast

            let validDraftPast = baseDraftPos + committedCount
            if validDraftPast < nPastDraft {
                let dMem = llama_get_memory(dCtx)
                _ = llama_memory_seq_rm(dMem, 0, validDraftPast, nPastDraft)
                nPastDraft = validDraftPast
            }
            contextLock.unlock()

            for (piece, dt) in acceptedPieces {
                if shouldExit() { break }
                onToken(piece, dt)
            }

            if hitTokenLimit || nextTargetToken == LLAMA_TOKEN_NULL { break }
            curToken = nextTargetToken
        }

        if shouldExit() || hitTokenLimit {
            let hasUnclosedThink = (fullResponse.contains("<think>") || promptStartsInThink) && !fullResponse.contains("</think>")
            closeInterruptedAssistantTurnInCache(
                ctx: ctx,
                vocab: vocab,
                hasUnclosedThink: hasUnclosedThink,
                batch: &batch
            )
        }

        onComplete(fullResponse)
    }

    @discardableResult
    public func Predict(
        _ prompt: String,
        _ tokenCallback: @escaping (String, Double) -> Bool,
        system_prompt: String? = nil,
        img_path: String? = nil,
        max_tokens: Int32? = nil
    ) throws -> String {
        var stoppedByCallback = false
        var collected = ""
        generate(
            prompt: prompt,
            systemPrompt: system_prompt,
            maxTokens: max_tokens,
            shouldExit: { stoppedByCallback },
            onToken: { str, dt in
                collected += str
                if tokenCallback(str, dt) {
                    stoppedByCallback = true
                }
            },
            onComplete: { _ in }
        )
        return collected
    }

    public func generate(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int32? = nil,
        shouldExit: @escaping () -> Bool,
        onToken: @escaping (String, Double) -> Void,
        onComplete: @escaping (String) -> Void
    ) {
        clearLastError()

        guard let ctx = context, let vocab = vocab else {
            let msg = "generate_aborted: context_or_vocab_nil"
            setLastError(msg)
            print("[LLaMa] \(msg)")
            onComplete("")
            return
        }

        let resolvedMaxTokens = maxTokens ?? contextParams.n_predict
        utf8CarryBuffer.removeAll(keepingCapacity: true)

        let batchSize = Int(max(contextParams.n_batch, 32))
        var batch = llama_batch_init(Int32(batchSize), 0, 1)
        defer { llama_batch_free(batch) }

        let pendingSig = pendingPrefixSnapshotSignature
        pendingPrefixSnapshotSignature = ""
        if nPast == 0,
           !pendingSig.isEmpty,
           let sys = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines),
           !sys.isEmpty {
            let fullFirstTurn = formatPrompt(userPrompt: prompt, systemPrompt: sys)
            nPast = 1
            let userOnlyTurn = formatPrompt(userPrompt: prompt, systemPrompt: sys)
            nPast = 0
            lastAppliedSystemPrompt = ""

            if fullFirstTurn.count > userOnlyTurn.count && fullFirstTurn.hasSuffix(userOnlyTurn) {
                let systemOnlyText = String(fullFirstTurn.dropLast(userOnlyTurn.count))
                let sysTokens = tokenize(
                    text: systemOnlyText,
                    addBos: contextParams.add_bos_token,
                    parseSpecial: contextParams.parse_special_tokens
                )
                var prefixDecodeError: String? = nil
                if !sysTokens.isEmpty && decodeTokensChunked(
                    ctx: ctx,
                    tokens: sysTokens,
                    startPos: &nPast,
                    batch: &batch,
                    batchSize: batchSize,
                    logitsOnLastOnly: false,
                    shouldExit: shouldExit,
                    errorMessage: &prefixDecodeError
                ) {
                    lastAppliedSystemPrompt = sys
                    turnStartPositions = [0, nPast]
                    savePrefixSnapshot(signature: pendingSig)
                }
            }
        }

        var effectiveFormatted = formatPrompt(userPrompt: prompt, systemPrompt: systemPrompt)
        let preliminaryTokens = tokenize(
            text: effectiveFormatted,
            addBos: (nPast == 0) && contextParams.add_bos_token,
            parseSpecial: contextParams.parse_special_tokens
        )

        guard !preliminaryTokens.isEmpty else {
            let msg = "generate_aborted: preliminary_tokens_empty"
            setLastError(msg)
            print("[LLaMa] \(msg)")
            onComplete("")
            return
        }

        let prevApplied = lastAppliedSystemPrompt
        shiftContextIfNeeded(
            incomingTokensCount: Int32(preliminaryTokens.count),
            reservedOutputTokens: resolvedMaxTokens
        )

        let promptTokens: [llama_token]
        if lastAppliedSystemPrompt != prevApplied && !prevApplied.isEmpty {
            effectiveFormatted = formatPrompt(userPrompt: prompt, systemPrompt: systemPrompt)
            promptTokens = tokenize(
                text: effectiveFormatted,
                addBos: (nPast == 0) && contextParams.add_bos_token,
                parseSpecial: contextParams.parse_special_tokens
            )
        } else {
            promptTokens = preliminaryTokens
        }

        guard !promptTokens.isEmpty else {
            let msg = "generate_aborted: prompt_tokens_empty"
            setLastError(msg)
            print("[LLaMa] \(msg)")
            onComplete("")
            return
        }

        let trimmedFormatted = effectiveFormatted.trimmingCharacters(in: .whitespacesAndNewlines)
        let promptStartsInThink = trimmedFormatted.hasSuffix("<think>")

        contextLock.lock()
        let nPastBeforeTurn = nPast
        if turnStartPositions.last != nPastBeforeTurn {
            turnStartPositions.append(nPastBeforeTurn)
        }
        contextLock.unlock()

        var promptDecodeError: String? = nil
        if !decodeTokensChunked(
            ctx: ctx,
            tokens: promptTokens,
            startPos: &nPast,
            batch: &batch,
            batchSize: batchSize,
            logitsOnLastOnly: true,
            shouldExit: shouldExit,
            errorMessage: &promptDecodeError
        ) {
            let msg = promptDecodeError ?? "prompt_decode_failed(tokens=\(promptTokens.count), nPast=\(nPast))"
            setLastError(msg)
            print("[LLaMa] generate aborted: \(msg)")
            onComplete("")
            return
        }
        _ = evalCallback?(0)

        guard let sampler = buildSamplerChain() else {
            let msg = "generate_aborted: sampler_chain_nil"
            setLastError(msg)
            print("[LLaMa] \(msg)")
            onComplete("")
            return
        }
        defer { llama_sampler_free(sampler) }

        if let dCtx = draftContext, let dVocab = draftVocab, contextParams.draft_n_max > 0 {
            contextLock.lock()
            if nPastDraft != nPastBeforeTurn {
                let dMem = llama_get_memory(dCtx)
                llama_memory_clear(dMem, true)
                nPastDraft = 0
            }
            contextLock.unlock()

            var draftPromptError: String? = nil
            if decodeTokensChunked(
                ctx: dCtx,
                tokens: promptTokens,
                startPos: &nPastDraft,
                batch: &batch,
                batchSize: batchSize,
                logitsOnLastOnly: true,
                shouldExit: shouldExit,
                errorMessage: &draftPromptError
            ) {
                runSpeculativeLoop(
                    ctx: ctx,
                    vocab: vocab,
                    dCtx: dCtx,
                    dVocab: dVocab,
                    sampler: sampler,
                    batch: &batch,
                    batchSize: batchSize,
                    maxTokensLimit: resolvedMaxTokens,
                    promptStartsInThink: promptStartsInThink,
                    shouldExit: shouldExit,
                    onToken: onToken,
                    onComplete: onComplete
                )
                return
            }
        }

        if contextParams.enable_native_mtp && hasNativeMTPLayers && contextParams.use_mtp && contextParams.draft_n_max > 0 {
            runNativeMTPLoop(
                ctx: ctx,
                vocab: vocab,
                sampler: sampler,
                batch: &batch,
                batchSize: batchSize,
                maxTokensLimit: resolvedMaxTokens,
                promptStartsInThink: promptStartsInThink,
                shouldExit: shouldExit,
                onToken: onToken,
                onComplete: onComplete
            )
            return
        }

        let nCtx = Int32(llama_n_ctx(ctx))
        var fullResponse = ""
        var generatedTokensCount: Int32 = 0
        var hitTokenLimit = false
        var stepStart = DispatchTime.now()

        while nPast < nCtx - 4 {
            if shouldExit() { break }
            if resolvedMaxTokens > 0 && generatedTokensCount >= resolvedMaxTokens {
                hitTokenLimit = true
                break
            }

            contextLock.lock()
            guard self.context != nil else {
                contextLock.unlock()
                setLastError("context_nil_before_sample")
                break
            }
            let newTokenId = llama_sampler_sample(sampler, ctx, -1)
            llama_sampler_accept(sampler, newTokenId)
            contextLock.unlock()

            if llama_vocab_is_eog(vocab, newTokenId) {
                decodeSingleTokenIntoCache(ctx: ctx, token: newTokenId, pos: &nPast, batch: &batch)
                break
            }

            generatedTokensCount += 1
            if !skipTokens.contains(newTokenId) {
                let piece = tokenToString(newTokenId)
                if !piece.isEmpty {
                    let now = DispatchTime.now()
                    let dt = Double(now.uptimeNanoseconds - stepStart.uptimeNanoseconds) / 1_000_000_000.0
                    stepStart = now
                    fullResponse += piece
                    onToken(piece, dt)
                }
            }

            if shouldExit() { break }
            if resolvedMaxTokens > 0 && generatedTokensCount >= resolvedMaxTokens {
                hitTokenLimit = true
                break
            }

            contextLock.lock()
            guard self.context != nil else {
                contextLock.unlock()
                setLastError("context_nil_before_decode")
                break
            }
            batch.n_tokens = 1
            batch.token[0] = newTokenId
            batch.pos[0] = nPast
            batch.n_seq_id[0] = 1
            batch.seq_id[0]![0] = 0
            batch.logits[0] = 1

            let currentPos = nPast
            let decodeStatus = llama_decode(ctx, batch)
            if decodeStatus == 0 {
                nPast += 1
            } else {
                let msg = formatDecodeError(
                    stage: "generate_loop",
                    status: decodeStatus,
                    pos: currentPos,
                    chunkSize: 1,
                    nCtx: UInt32(nCtx)
                )
                lastError = msg
                print("[LLaMa] \(msg)")
            }
            contextLock.unlock()

            if decodeStatus != 0 { break }
        }

        if shouldExit() || hitTokenLimit {
            let hasUnclosedThink = (fullResponse.contains("<think>") || promptStartsInThink) && !fullResponse.contains("</think>")
            closeInterruptedAssistantTurnInCache(
                ctx: ctx,
                vocab: vocab,
                hasUnclosedThink: hasUnclosedThink,
                batch: &batch
            )
        }

        onComplete(fullResponse)
    }
}
