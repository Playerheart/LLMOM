//
//  LLMFarm/Settings/ChatSettings/ChatSettingsView.swift
//  LLMFarm
//

import SwiftUI
import UniformTypeIdentifiers
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

struct ChatSettingsView: View {

    @Binding var add_chat_dialog: Bool
    @Binding var edit_chat_dialog: Bool
    @Binding var toggleSettings: Bool

    @EnvironmentObject var aiChatModel: AIChatModel
    @ObservedObject private var voiceManager = VoiceAssistantManager.shared

    @State private var model_not_selected_alert = false
    @State private var appSettingsTab: Int = 0
    @State private var showAppSettingsSheet: Bool = false

    @State private var chat_title: String = ""
    @State private var chat_icon: String = "bubble.left.and.bubble.right.fill"
    @State private var chat_icons = [
        "bubble.left.and.bubble.right.fill",
        "cpu.fill",
        "sparkles",
        "doc.text.magnifyingglass",
        "chevron.left.forwardslash.chevron.right",
        "brain.head.profile",
        "waveform",
        "lightbulb.fill"
    ]
    @State private var model_inferences = ["llama"]
    @State private var ggjt_v3_inferences = ["gptneox", "gpt2", "replit", "starcoder"]
    @State private var model_inference = "llama"
    @State private var ggjt_v3_inference = "gpt2"
    @State private var model_inference_inner = "llama"
    @State private var chat_settings_template: ChatSettingsTemplate = ChatSettingsTemplate()
    @State private var chat_setting_templates = get_model_setting_templates()
    @State private var applying_template: Bool = false

    @State private var model_file_url: URL = URL(filePath: "/")
    @State private var model_file_path: String = "Select model"
    @State private var models_previews = getFileListByExts(exts: [".gguf"]) ?? []
    @State private var clip_model_file_url: URL = URL(filePath: "/")
    @State private var clip_model_file_path: String = "Select Clip model"
    @State private var clip_model_title: String = ""
    @State private var loras_previews = getFileListByExts(dir: "lora_adapters", exts: [".bin", ".gguf"]) ?? []
    @State private var lora_adapters: [Dictionary<String, Any>] = []
    @State private var lora_file_url: URL = URL(filePath: "/")
    @State private var lora_file_path: String = "Add LoRA adapter"
    @State private var lora_title: String = ""
    @State private var lora_file_scale: Float = 1.0
    @State private var has_lora: Bool = false
    @State private var has_clip: Bool = false

    @State private var enable_thinking: Bool = false
    @State private var supports_thinking: Bool = false
    @State private var supports_draft_mtp: Bool = false
    @State private var is_draft_mtp_active: Bool = false
    @State private var use_mtp: Bool = false
    @State private var draft_model_path: String = ""
    @State private var draft_n_max: Int32 = 0
    @State private var draft_p_min: Float = 0.75

    @State private var model_context: Int32 = ModelPresetDetector.deviceContextLength()
    @State private var model_n_batch: Int32 = 1024
    @State private var n_predict: Int32 = 0
    @State private var numberOfThreads: Int32 = 0
    @State private var use_metal: Bool = true
    @State private var use_clip_metal: Bool = true
    @State private var mlock: Bool = false
    @State private var mmap: Bool = true
    @State private var flash_attn: Bool = true
    @State private var kv_cache_type: String = "Q8_0"

    @State private var prompt_format: String = "{{prompt}}"
    @State private var warm_prompt: String = "\n\n\n"
    @State private var skip_tokens: String = ""
    @State private var reverse_prompt: String = ""
    @State private var add_bos_token: Bool = true
    @State private var add_eos_token: Bool = false
    @State private var parse_special_tokens: Bool = true
    @State private var auto_chat_template: Bool = true

    @State private var model_temp: Float = 0.65
    @State private var model_top_k: Int32 = 40
    @State private var model_top_p: Float = 0.9
    @State private var model_min_p: Float = 0.05
    @State private var model_repeat_last_n: Int32 = 128
    @State private var model_repeat_penalty: Float = 1.15
    @State private var mirostat: Int32 = 0
    @State private var mirostat_tau: Float = 5.0
    @State private var mirostat_eta: Float = 0.1
    @State private var tfs_z: Float = 1.0
    @State private var typical_p: Float = 1.0
    @State private var grammar: String = "<None>"
    @State private var model_sampling = "temperature"
    @State private var model_samplings = ["temperature", "greedy", "mirostat", "mirostat_v2"]
    @State private var grammars_previews = get_grammars_list() ?? []

    @State private var save_load_state: Bool = true
    @State private var save_as_template_name: String = "My Template"
    @State private var chat_style: String = "DocC"
    @State private var chat_styles = ["None", "DocC", "Basic", "GitHub"]

    @State private var ragTop: Int = 5
    @State private var chunkSize: Int = 850
    @State private var chunkOverlap: Int = 160
    @State private var currentModel: EmbeddingModelType = .minilmMultiQA
    @State private var comparisonAlgorithm: SimilarityMetricType = .dotproduct
    @State private var chunkMethod: TextSplitterType = .recursive

    private var initialChunkSize: Int = 850
    private var initialChunkOverlap: Int = 160
    private var initialEmbeddingModel: EmbeddingModelType = .minilmMultiQA
    private var initialComparisonAlgorithm: SimilarityMetricType = .dotproduct
    private var initialChunkMethod: TextSplitterType = .recursive

    @State private var tabIndex = 0
    @State private var showAdvancedSettings: Bool = false

    #if arch(x86_64)
    var hardware_arch = "x86_64"
    #else
    var hardware_arch = "arm64"
    #endif
    @Binding var after_chat_edit: () -> Void
    private var chat_name: String = ""

    func refresh_templates() {
        chat_setting_templates = get_model_setting_templates()
    }

    init(add_chat_dialog: Binding<Bool>, edit_chat_dialog: Binding<Bool>,
         after_chat_edit: Binding<() -> Void>, toggleSettings: Binding<Bool>) {
        self._add_chat_dialog = add_chat_dialog
        self._edit_chat_dialog = edit_chat_dialog
        self._after_chat_edit = after_chat_edit
        self._toggleSettings = toggleSettings
    }

    init(add_chat_dialog: Binding<Bool>, edit_chat_dialog: Binding<Bool>,
         chat_name: String, after_chat_edit: Binding<() -> Void>, toggleSettings: Binding<Bool>) {
        self._add_chat_dialog = add_chat_dialog
        self._edit_chat_dialog = edit_chat_dialog
        self._after_chat_edit = after_chat_edit
        self._toggleSettings = toggleSettings
        self.chat_name = chat_name
        guard let chat_config = getChatInfo(chat_name) else { return }

        if let title = chat_config["title"] as? String { self._chat_title = State(initialValue: title) }
        if let model = chat_config["model"] as? String {
            self._model_file_path = State(initialValue: model)
            let fullModelPath = get_path_by_short_name(model)
            let detectedBase = ModelPresetDetector.detect(from: model, filePath: fullModelPath, enableThinking: nil)
            let savedThinking = (chat_config["enable_thinking"] as? Bool) ?? detectedBase.autoEnableThinking
            self._enable_thinking = State(initialValue: savedThinking)
            let detected = ModelPresetDetector.detect(from: model, filePath: fullModelPath, enableThinking: savedThinking)
            self._supports_thinking = State(initialValue: detected.supportsThinking)

            let savedDraftModel = (chat_config["draft_model"] as? String) ?? ""
            self._draft_model_path = State(initialValue: savedDraftModel)
            let hasExternalDraft = !savedDraftModel.isEmpty && savedDraftModel != "Select model"
            let canUseMTP = detected.supportsDraftMTP || hasExternalDraft
            self._supports_draft_mtp = State(initialValue: canUseMTP)

            let activeMTP = (chat_config["use_mtp"] as? Bool) ?? canUseMTP
            self._is_draft_mtp_active = State(initialValue: activeMTP)
            self._use_mtp = State(initialValue: activeMTP)
            self._draft_n_max = State(initialValue: (chat_config["draft_n_max"] as? Int32) ?? detected.draftNMax)
            self._draft_p_min = State(initialValue: (chat_config["draft_p_min"] as? Float) ?? detected.draftPMin)

            let savedTemplate = chat_config["model_settings_template"] as? String ?? ""
            var tmpl = ChatSettingsTemplate()
            if !savedTemplate.isEmpty && savedTemplate != "Custom" {
                tmpl.template_name = savedTemplate
            } else {
                tmpl.template_name = detected.familyName
            }
            self._chat_settings_template = State(initialValue: tmpl)
        }
        if let clip = chat_config["clip_model"] as? String {
            self._clip_model_file_path = State(initialValue: clip)
            if get_path_by_short_name(clip) != nil {
                self._has_clip = State(initialValue: true)
            }
        }
        if let adapters = chat_config["lora_adapters"] as? [Dictionary<String, Any>], let first = adapters.first,
           let adapterName = first["adapter"] as? String {
            self._lora_file_path = State(initialValue: adapterName)
            self._lora_file_scale = State(initialValue: (first["scale"] as? Float) ?? 1.0)
            if get_path_by_short_name(adapterName, dest: "lora_adapters") != nil {
                self._has_lora = State(initialValue: true)
            }
        }
        if let icon = chat_config["icon"] as? String { self._chat_icon = State(initialValue: icon) }
        if let inf = chat_config["model_inference"] as? String {
            self._model_inference = State(initialValue: inf)
            self._model_inference_inner = State(initialValue: inf)
        }
        if let val = chat_config["use_metal"] as? Bool { self._use_metal = State(initialValue: val) }
        if let val = chat_config["use_clip_metal"] as? Bool { self._use_clip_metal = State(initialValue: val) }
        #if os(iOS)
        self._mlock = State(initialValue: false)
        #else
        if let val = chat_config["mlock"] as? Bool { self._mlock = State(initialValue: val) }
        #endif
        if let val = chat_config["mmap"] as? Bool { self._mmap = State(initialValue: val) }
        if let val = chat_config["flash_attn"] as? Bool { self._flash_attn = State(initialValue: val) }
        if let val = chat_config["kv_cache_type"] as? String { self._kv_cache_type = State(initialValue: val) }
        if let val = chat_config["prompt_format"] as? String { self._prompt_format = State(initialValue: val) }
        if let val = chat_config["warm_prompt"] as? String { self._warm_prompt = State(initialValue: val) }
        if let val = chat_config["reverse_prompt"] as? String { self._reverse_prompt = State(initialValue: val) }
        if let val = chat_config["skip_tokens"] as? String { self._skip_tokens = State(initialValue: val) }
        if let val = chat_config["numberOfThreads"] as? Int32 { self._numberOfThreads = State(initialValue: val) }
        if let val = chat_config["context"] as? Int32 { self._model_context = State(initialValue: val) }
        if let val = chat_config["n_batch"] as? Int32 { self._model_n_batch = State(initialValue: val) }
        if let val = chat_config["n_predict"] as? Int32 { self._n_predict = State(initialValue: val) }
        if let val = chat_config["top_k"] as? Int32 { self._model_top_k = State(initialValue: val) }
        if let tempVal = chat_config["temp"] as? Float {
            self._model_temp = State(initialValue: tempVal)
            if tempVal <= 0 {
                self._model_sampling = State(initialValue: "greedy")
            }
        }
        if let val = chat_config["top_p"] as? Float { self._model_top_p = State(initialValue: val) }
        if let val = chat_config["min_p"] as? Float { self._model_min_p = State(initialValue: val) }
        if let val = chat_config["repeat_penalty"] as? Float { self._model_repeat_penalty = State(initialValue: val) }
        if let val = chat_config["repeat_last_n"] as? Int32 { self._model_repeat_last_n = State(initialValue: val) }
        if let miro = chat_config["mirostat"] as? Int32 {
            self._mirostat = State(initialValue: miro)
            if miro == 1 {
                self._model_sampling = State(initialValue: "mirostat")
            } else if miro == 2 {
                self._model_sampling = State(initialValue: "mirostat_v2")
            }
        }
        if let val = chat_config["mirostat_tau"] as? Float { self._mirostat_tau = State(initialValue: val) }
        if let val = chat_config["mirostat_eta"] as? Float { self._mirostat_eta = State(initialValue: val) }
        if let val = chat_config["tfs_z"] as? Float { self._tfs_z = State(initialValue: val) }
        if let val = chat_config["typical_p"] as? Float { self._typical_p = State(initialValue: val) }
        if let val = chat_config["grammar"] as? String { self._grammar = State(initialValue: val) }
        if let val = chat_config["add_bos_token"] as? Bool { self._add_bos_token = State(initialValue: val) }
        if let val = chat_config["add_eos_token"] as? Bool { self._add_eos_token = State(initialValue: val) }
        if let val = chat_config["parse_special_tokens"] as? Bool { self._parse_special_tokens = State(initialValue: val) }
        if let val = chat_config["auto_chat_template"] as? Bool { self._auto_chat_template = State(initialValue: val) }
        if let val = chat_config["save_load_state"] as? Bool { self._save_load_state = State(initialValue: val) }
        if let val = chat_config["chat_style"] as? String { self._chat_style = State(initialValue: val) }

        let loadedChunkSize = chat_config["chunk_size"] as? Int ?? self.chunkSize
        let loadedChunkOverlap = chat_config["chunk_overlap"] as? Int ?? self.chunkOverlap
        let loadedRagTop = chat_config["rag_top"] as? Int ?? self.ragTop
        self._chunkSize = State(initialValue: loadedChunkSize)
        self._chunkOverlap = State(initialValue: loadedChunkOverlap)
        self._ragTop = State(initialValue: loadedRagTop)
        self.initialChunkSize = loadedChunkSize
        self.initialChunkOverlap = loadedChunkOverlap

        if let curMdl = chat_config["current_model"] as? String {
            let parsed = getCurrentModelFromStr(curMdl)
            self._currentModel = State(initialValue: parsed)
            self.initialEmbeddingModel = parsed
        }
        if let compAlg = chat_config["comparison_algorithm"] as? String {
            let parsed = getComparisonAlgorithmFromStr(compAlg)
            self._comparisonAlgorithm = State(initialValue: parsed)
            self.initialComparisonAlgorithm = parsed
        }
        if let chunkMtd = chat_config["chunk_method"] as? String {
            let parsed = getChunkMethodFromStr(chunkMtd)
            self._chunkMethod = State(initialValue: parsed)
            self.initialChunkMethod = parsed
        }
    }

    private func dismissKeyboard() {
        #if os(iOS)
        UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
        #endif
    }

    private var availableDraftModels: [String] {
        models_previews.filter { $0 != model_file_path && !$0.isEmpty }
    }

    private func applyDetectedPreset(for fileName: String, preserveManualThinking: Bool = false) {
        guard !fileName.isEmpty, fileName != "Select model" else { return }
        let fullPath = model_file_url.path != "/" ? model_file_url.path : get_path_by_short_name(fileName)
        let initialProbe = ModelPresetDetector.detect(from: fileName, filePath: fullPath, enableThinking: nil)

        if !preserveManualThinking {
            enable_thinking = initialProbe.autoEnableThinking
        }

        let preset = ModelPresetDetector.detect(
            from: fileName,
            filePath: fullPath,
            enableThinking: enable_thinking
        )

        supports_thinking = preset.supportsThinking
        prompt_format = preset.promptFormat
        reverse_prompt = preset.reversePrompt
        skip_tokens = preset.skipTokens
        add_bos_token = preset.addBosToken
        add_eos_token = preset.addEosToken
        parse_special_tokens = preset.parseSpecialTokens
        auto_chat_template = preset.autoChatTemplate
        model_temp = preset.temp
        model_top_k = preset.topK
        model_top_p = preset.topP
        model_min_p = preset.minP
        model_repeat_penalty = preset.repeatPenalty
        model_repeat_last_n = preset.repeatLastN
        mirostat = preset.mirostat
        model_sampling = "temperature"

        // При переключении тумблера enable_thinking сохраняем пользовательские настройки контекста, KV-кэша и MTP
        if preserveManualThinking {
            return
        }

        chat_settings_template.template_name = preset.familyName
        if draft_model_path == fileName {
            draft_model_path = ""
        }
        let hasExternalDraft = !draft_model_path.isEmpty
        supports_draft_mtp = preset.supportsDraftMTP || hasExternalDraft
        is_draft_mtp_active = supports_draft_mtp
        use_mtp = supports_draft_mtp
        draft_n_max = preset.draftNMax
        draft_p_min = preset.draftPMin

        if preset.isVisionModel {
            has_clip = true
        }
        model_context = preset.recommendedContext
        model_n_batch = min(1024, preset.recommendedContext)
        kv_cache_type = preset.kvCacheType
        use_metal = hardware_arch == "x86_64" ? false : true
        flash_attn = true
        mmap = true
        #if os(iOS)
        mlock = false
        #endif
    }

    func apply_setting_template(template: ChatSettingsTemplate) {
        if template.template_name == "Custom" { return }
        model_inference = template.inference
        model_inference_inner = template.inference
        prompt_format = template.prompt_format
        model_context = ModelPresetDetector.deviceContextLength()
        model_n_batch = min(template.n_batch, model_context)
        model_temp = template.temp
        model_top_k = template.top_k
        model_top_p = template.top_p
        model_repeat_penalty = template.repeat_penalty
        model_repeat_last_n = template.repeat_last_n
        reverse_prompt = template.reverse_prompt
        use_metal = hardware_arch == "x86_64" ? false : template.use_metal
        use_clip_metal = template.use_clip_metal
        mirostat = 0
        model_sampling = "temperature"
        grammar = template.grammar
        numberOfThreads = template.numberOfThreads
        add_bos_token = template.add_bos_token
        add_eos_token = template.add_eos_token
        parse_special_tokens = template.parse_special_tokens
        let trimmedFmt = template.prompt_format.trimmingCharacters(in: .whitespacesAndNewlines)
        auto_chat_template = (trimmedFmt.isEmpty || trimmedFmt == "{{prompt}}")
        mmap = template.mmap
        #if os(iOS)
        mlock = false
        #else
        mlock = template.mlock
        #endif
        tfs_z = template.tfs_z
        typical_p = template.typical_p
        flash_attn = template.flash_attn
        skip_tokens = template.skip_tokens
        run_after_delay(delay: 1200) { applying_template = false }
    }

    private func validateAndNormalizeSettings() {
        let deviceRecommended = ModelPresetDetector.deviceContextLength()
        let maxSafeContext = max(deviceRecommended * 2, 32768)
        model_context = min(max(model_context, 512), maxSafeContext)
        model_n_batch = min(max(model_n_batch, 32), model_context)

        let allowedKVCache = ["F16", "Q8_0", "Q4_0"]
        if !allowedKVCache.contains(kv_cache_type) {
            kv_cache_type = "Q8_0"
        }
        // llama.cpp требует Flash Attention для квантованного V-кэша
        if kv_cache_type != "F16" && !flash_attn {
            flash_attn = true
        }

        if !supports_thinking {
            enable_thinking = false
        }

        if draft_model_path == model_file_path {
            draft_model_path = ""
        }
        if !use_mtp {
            is_draft_mtp_active = false
        } else {
            is_draft_mtp_active = true
        }

        if clip_model_file_path.isEmpty || clip_model_file_path == "Select Clip model" {
            has_clip = false
        }
        if lora_file_path.isEmpty || lora_file_path == "Add LoRA adapter" {
            has_lora = false
        }

        model_temp = max(0.0, model_temp)
        model_top_p = min(max(0.0, model_top_p), 1.0)
        model_min_p = min(max(0.0, model_min_p), 1.0)

        chunkSize = max(128, chunkSize)
        chunkOverlap = min(max(0, chunkOverlap), max(0, chunkSize - 32))
        ragTop = min(max(1, ragTop), 20)
    }

    private func invalidateStaleRAGIndexIfNeeded() {
        guard edit_chat_dialog, !chat_name.isEmpty else { return }
        let ragConfigChanged =
            chunkSize != initialChunkSize ||
            chunkOverlap != initialChunkOverlap ||
            currentModel != initialEmbeddingModel ||
            comparisonAlgorithm != initialComparisonAlgorithm ||
            chunkMethod != initialChunkMethod

        guard ragConfigChanged else { return }

        guard let docsRoot = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return
        }
        let chatRagDir = docsRoot
            .appendingPathComponent("documents")
            .appendingPathComponent(chat_name)

        if let items = try? FileManager.default.contentsOfDirectory(
            at: chatRagDir,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ) {
            for item in items where item.lastPathComponent != "docs" {
                try? FileManager.default.removeItem(at: item)
            }
        }
        aiChatModel.refreshRAGDocumentsState()
    }

    func get_chat_options_dict(is_template: Bool = false) -> Dictionary<String, Any> {
        let trimmedFmt = prompt_format.trimmingCharacters(in: .whitespacesAndNewlines)
        let resolvedAutoTemplate = (trimmedFmt.isEmpty || trimmedFmt == "{{prompt}}") ? auto_chat_template : false
        var options: Dictionary<String, Any> = [
            "model": model_file_path,
            "model_settings_template": chat_settings_template.template_name,
            "enable_thinking": enable_thinking,
            "use_mtp": use_mtp,
            "draft_model": draft_model_path,
            "draft_n_max": draft_n_max,
            "draft_p_min": draft_p_min,
            "clip_model": has_clip ? clip_model_file_path : "Select Clip model",
            "lora_adapters": lora_adapters,
            "title": chat_title,
            "icon": chat_icon,
            "model_inference": model_inference_inner,
            "use_metal": use_metal,
            "use_clip_metal": use_clip_metal,
            "mlock": mlock,
            "mmap": mmap,
            "prompt_format": prompt_format,
            "warm_prompt": warm_prompt,
            "reverse_prompt": reverse_prompt,
            "numberOfThreads": Int32(numberOfThreads),
            "context": Int32(model_context),
            "n_batch": Int32(model_n_batch),
            "n_predict": Int32(n_predict),
            "temp": Float(model_temp),
            "repeat_last_n": Int32(model_repeat_last_n),
            "repeat_penalty": Float(model_repeat_penalty),
            "top_k": Int32(model_top_k),
            "top_p": Float(model_top_p),
            "min_p": Float(model_min_p),
            "mirostat": mirostat,
            "mirostat_eta": mirostat_eta,
            "mirostat_tau": mirostat_tau,
            "tfs_z": tfs_z,
            "typical_p": typical_p,
            "grammar": grammar,
            "add_bos_token": add_bos_token,
            "add_eos_token": add_eos_token,
            "parse_special_tokens": parse_special_tokens,
            "auto_chat_template": resolvedAutoTemplate,
            "flash_attn": flash_attn,
            "kv_cache_type": kv_cache_type,
            "save_load_state": save_load_state,
            "skip_tokens": skip_tokens,
            "chat_style": chat_style,
            "chunk_size": chunkSize,
            "chunk_overlap": chunkOverlap,
            "rag_top": ragTop,
            "current_model": String(describing: currentModel),
            "comparison_algorithm": String(describing: comparisonAlgorithm),
            "chunk_method": String(describing: chunkMethod)
        ]
        if is_template {
            options["template_name"] = save_as_template_name
        }
        return options
    }

    func save_chat_settings() {
        dismissKeyboard()
        if model_file_path == "Select model" || model_file_path.isEmpty {
            model_not_selected_alert = true
            return
        }
        if model_file_url.path != "/", let sandbox_path = CopyFileToSandbox(url: model_file_url, dest: "models") {
            model_file_path = sandbox_path
        }
        if lora_file_url.path != "/", let sandbox_path = CopyFileToSandbox(url: lora_file_url, dest: "lora_adapters") {
            lora_file_path = sandbox_path
        }
        if clip_model_file_url.path != "/", let sandbox_path = CopyFileToSandbox(url: clip_model_file_url, dest: "models") {
            clip_model_file_path = sandbox_path
        }

        validateAndNormalizeSettings()

        lora_adapters.removeAll()
        if has_lora && !lora_file_path.isEmpty && lora_file_path != "Add LoRA adapter" {
            lora_adapters.append(["adapter": lora_file_path, "scale": lora_file_scale])
        }

        let options = get_chat_options_dict()
        _ = CreateChat(options, edit_chat_dialog: self.edit_chat_dialog, chat_name: self.chat_name)
        invalidateStaleRAGIndexIfNeeded()
        add_chat_dialog = false
        edit_chat_dialog = false
        after_chat_edit()
    }

    var body: some View {
        VStack(spacing: 8) {
            SettingsHeaderView(
                add_chat_dialog: $add_chat_dialog,
                edit_chat_dialog: $edit_chat_dialog,
                model_title: $chat_title,
                model_not_selected_alert: $model_not_selected_alert,
                save_chat_settings: save_chat_settings,
                onBackToBasic: showAdvancedSettings ? {
                    dismissKeyboard()
                    withAnimation(.easeInOut(duration: 0.2)) {
                        showAdvancedSettings = false
                    }
                } : nil
            )
            .padding(.horizontal, 12)

            if showAdvancedSettings {
                ChatSettingTabs(index: $tabIndex, edit_chat_dialog: $edit_chat_dialog)
                    .onChange(of: tabIndex) { _ in
                        dismissKeyboard()
                    }
            }

            if !showAdvancedSettings {
                ScrollView {
                    VStack(spacing: 12) {
                        GroupBox(label: Text("chatSettings.section.basic")) {
                            BasicSettingsView(
                                chat_title: $chat_title,
                                model_icon: $chat_icon,
                                model_icons: $chat_icons,
                                model_inferences: $model_inferences,
                                ggjt_v3_inferences: $ggjt_v3_inferences,
                                model_inference: $model_inference,
                                ggjt_v3_inference: $ggjt_v3_inference,
                                model_inference_inner: $model_inference_inner,
                                model_settings_template: $chat_settings_template,
                                model_setting_templates: $chat_setting_templates,
                                applying_template: $applying_template,
                                apply_setting_template: apply_setting_template
                            )
                        }

                        GroupBox(label: Text("chatSettings.section.model")) {
                            ModelSettingsView(
                                model_file_url: $model_file_url,
                                model_file_path: $model_file_path,
                                model_title: $chat_title,
                                clip_model_file_url: $clip_model_file_url,
                                clip_model_file_path: $clip_model_file_path,
                                clip_model_title: $clip_model_title,
                                lora_file_url: $lora_file_url,
                                lora_file_path: $lora_file_path,
                                lora_title: $lora_title,
                                lora_file_scale: $lora_file_scale,
                                add_chat_dialog: $add_chat_dialog,
                                edit_chat_dialog: $edit_chat_dialog,
                                toggleSettings: $toggleSettings,
                                models_previews: $models_previews,
                                loras_previews: $loras_previews,
                                has_lora: $has_lora,
                                has_clip: $has_clip
                            )
                        }
                        .onChange(of: model_file_path) { newModel in
                            applyDetectedPreset(for: newModel, preserveManualThinking: false)
                        }

                        if supports_thinking {
                            GroupBox(label: Text("chatSettings.thinking.section")) {
                                VStack(alignment: .leading, spacing: 8) {
                                    Toggle(isOn: $enable_thinking) {
                                        HStack(spacing: 6) {
                                            Text("chatSettings.thinking.toggle")
                                            SettingInfoButton(
                                                titleKey: "chatSettings.thinking.toggle",
                                                descriptionKey: "chatSettings.thinking.desc"
                                            )
                                        }
                                    }
                                    .onChange(of: enable_thinking) { _ in
                                        applyDetectedPreset(for: model_file_path, preserveManualThinking: true)
                                    }

                                    if enable_thinking {
                                        HStack(alignment: .top, spacing: 8) {
                                            Image(systemName: "exclamationmark.triangle.fill")
                                                .foregroundColor(.orange)
                                                .font(.footnote)
                                            Text("chatSettings.thinking.slowWarning")
                                                .font(.caption)
                                                .foregroundColor(.orange)
                                                .fixedSize(horizontal: false, vertical: true)
                                        }
                                        .padding(8)
                                        .background(Color.orange.opacity(0.12))
                                        .cornerRadius(8)
                                    }
                                }
                                .padding(.vertical, 4)
                            }
                        }

                        GroupBox(label: Text("chatSettings.autoSummary.title")) {
                            VStack(alignment: .leading, spacing: 8) {
                                Toggle(isOn: $use_mtp) {
                                    HStack(spacing: 6) {
                                        Circle()
                                            .fill(is_draft_mtp_active ? Color.green : Color.secondary.opacity(0.45))
                                            .frame(width: 9, height: 9)
                                            .shadow(
                                                color: is_draft_mtp_active ? Color.green.opacity(0.55) : Color.clear,
                                                radius: 4
                                            )
                                        Text("chatSettings.autoSummary.draftMode")
                                    }
                                }
                                .onChange(of: use_mtp) { newValue in
                                    is_draft_mtp_active = newValue
                                }

                                if use_mtp && !availableDraftModels.isEmpty {
                                    HStack {
                                        Text("Draft GGUF")
                                            .foregroundColor(.secondary)
                                        Spacer()
                                        Menu {
                                            Button {
                                                draft_model_path = ""
                                            } label: {
                                                if draft_model_path.isEmpty {
                                                    Label("Auto / Built-in MTP", systemImage: "checkmark")
                                                } else {
                                                    Text("Auto / Built-in MTP")
                                                }
                                            }
                                            ForEach(availableDraftModels, id: \.self) { candidate in
                                                Button {
                                                    draft_model_path = candidate
                                                } label: {
                                                    if draft_model_path == candidate {
                                                        Label(candidate, systemImage: "checkmark")
                                                    } else {
                                                        Text(candidate)
                                                    }
                                                }
                                            }
                                        } label: {
                                            HStack(spacing: 4) {
                                                Text(draft_model_path.isEmpty ? "Auto / MTP" : draft_model_path)
                                                    .lineLimit(1)
                                                    .truncationMode(.middle)
                                                Image(systemName: "chevron.up.chevron.down")
                                                    .font(.caption2)
                                            }
                                            .foregroundColor(.accentColor)
                                        }
                                    }
                                }

                                Divider()
                                HStack {
                                    Text("prediction.context")
                                    Spacer()
                                    Text("\(model_context) tokens")
                                        .foregroundColor(.secondary)
                                        .monospacedDigit()
                                }
                                HStack {
                                    Text("chatSettings.autoSummary.preset")
                                    Spacer()
                                    Text(chat_settings_template.template_name)
                                        .foregroundColor(.secondary)
                                }
                                HStack {
                                    Text("chatSettings.autoSummary.precision")
                                    Spacer()
                                    Text(
                                        supports_thinking && enable_thinking
                                            ? "Temp \(String(format: "%.2f", model_temp)) • Min-P \(String(format: "%.2f", model_min_p)) • <think>"
                                            : "Temp \(String(format: "%.2f", model_temp)) • Min-P \(String(format: "%.2f", model_min_p))"
                                    )
                                    .foregroundColor(.secondary)
                                    .monospacedDigit()
                                }
                            }
                            .font(.footnote)
                            .padding(.vertical, 4)
                        }

                        GroupBox(label: Text("voice.section.title")) {
                            VStack(alignment: .leading, spacing: 16) {
                                HStack(spacing: 10) {
                                    Text("voice.preset.label")
                                        .font(.subheadline)
                                        .lineLimit(1)
                                        .layoutPriority(1)

                                    Spacer(minLength: 8)

                                    Menu {
                                        ForEach(TTSVoicePreset.allCases) { preset in
                                            Button {
                                                voiceManager.selectedVoicePreset = preset
                                            } label: {
                                                if voiceManager.selectedVoicePreset == preset {
                                                    Label(preset.titleKey, systemImage: "checkmark")
                                                } else {
                                                    Text(preset.titleKey)
                                                }
                                            }
                                        }
                                    } label: {
                                        HStack(spacing: 6) {
                                            Text(voiceManager.selectedVoicePreset.titleKey)
                                                .font(.subheadline)
                                                .lineLimit(1)
                                                .truncationMode(.tail)
                                            Image(systemName: "chevron.up.chevron.down")
                                                .font(.caption2)
                                        }
                                        .padding(.horizontal, 10)
                                        .padding(.vertical, 6)
                                        .frame(maxWidth: 185, alignment: .trailing)
                                        .background(Color.secondary.opacity(0.14))
                                        .clipShape(Capsule())
                                    }

                                    Button {
                                        voiceManager.previewCurrentVoice()
                                    } label: {
                                        Image(systemName: "play.circle.fill")
                                            .font(.title3)
                                            .foregroundColor(.accentColor)
                                    }
                                    .buttonStyle(.borderless)
                                }

                                VStack(alignment: .leading, spacing: 8) {
                                    Text("voice.speed.label")
                                        .font(.subheadline)
                                    Picker("", selection: $voiceManager.speechSpeed) {
                                        ForEach(TTSSpeechSpeed.allCases) { speed in
                                            Text(speed.title).tag(speed)
                                        }
                                    }
                                    .pickerStyle(.segmented)
                                }

                                Divider()

                                Toggle(isOn: $voiceManager.autoSpeakStreaming) {
                                    HStack(spacing: 6) {
                                        Text("voice.autoStream.toggle")
                                            .fixedSize(horizontal: false, vertical: true)
                                        SettingInfoButton(
                                            titleKey: "voice.autoStream.toggle",
                                            descriptionKey: "voice.autoStream.desc"
                                        )
                                    }
                                }
                            }
                            .padding(.vertical, 6)
                        }

                        GroupBox(label: Text("chatSettings.section.appManage")) {
                            VStack(spacing: 0) {
                                Button {
                                    appSettingsTab = 0
                                    showAppSettingsSheet = true
                                } label: {
                                    HStack {
                                        Image(systemName: "square.stack.3d.up.fill")
                                            .foregroundColor(.accentColor)
                                            .frame(width: 24)
                                        Text("appSettings.tab.models")
                                        Spacer()
                                        Image(systemName: "chevron.right")
                                            .foregroundColor(.secondary)
                                    }
                                    .padding(.vertical, 10)
                                }
                                .buttonStyle(.plain)

                                Divider()

                                Button {
                                    appSettingsTab = 1
                                    showAppSettingsSheet = true
                                } label: {
                                    HStack {
                                        Image(systemName: "square.and.arrow.down.on.square.fill")
                                            .foregroundColor(.accentColor)
                                            .frame(width: 24)
                                        Text("appSettings.tab.download")
                                        Spacer()
                                        Image(systemName: "chevron.right")
                                            .foregroundColor(.secondary)
                                    }
                                    .padding(.vertical, 10)
                                }
                                .buttonStyle(.plain)

                                Divider()

                                Button {
                                    appSettingsTab = 2
                                    showAppSettingsSheet = true
                                } label: {
                                    HStack {
                                        Image(systemName: "info.circle.fill")
                                            .foregroundColor(.accentColor)
                                            .frame(width: 24)
                                        Text("appSettings.tab.info")
                                        Spacer()
                                        Image(systemName: "chevron.right")
                                            .foregroundColor(.secondary)
                                    }
                                    .padding(.vertical, 10)
                                }
                                .buttonStyle(.plain)
                            }
                        }

                        Button {
                            dismissKeyboard()
                            withAnimation(.easeInOut(duration: 0.2)) {
                                showAdvancedSettings = true
                            }
                        } label: {
                            HStack {
                                Image(systemName: "gearshape.2")
                                    .foregroundColor(.accentColor)
                                Text("chatSettings.advanced.open")
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .foregroundColor(.secondary)
                            }
                            .padding()
                            .background(Color.secondary.opacity(0.12))
                            .cornerRadius(12)
                        }
                        .buttonStyle(.plain)
                    }
                    .padding(.horizontal, 12)
                    .padding(.bottom, 12)
                }
                .scrollDismissesKeyboard(.interactively)
            } else {
                TabView(selection: $tabIndex) {
                    ScrollView {
                        GroupBox(label: Text("chatSettings.section.prediction")) {
                            PredictionSettingsView(
                                model_context: $model_context,
                                model_n_batch: $model_n_batch,
                                n_predict: $n_predict,
                                numberOfThreads: $numberOfThreads,
                                use_metal: $use_metal,
                                use_clip_metal: $use_clip_metal,
                                mlock: $mlock,
                                mmap: $mmap,
                                flash_attn: $flash_attn,
                                kv_cache_type: $kv_cache_type,
                                model_inference: $model_inference,
                                model_inference_inner: $model_inference_inner,
                                has_clip: $has_clip
                            )
                        }
                        .padding(.horizontal, 10)
                        .padding(.bottom, 12)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .tag(0)

                    PromptSettingsView(
                        prompt_format: $prompt_format,
                        warm_prompt: $warm_prompt,
                        skip_tokens: $skip_tokens,
                        reverse_prompt: $reverse_prompt,
                        add_bos_token: $add_bos_token,
                        add_eos_token: $add_eos_token,
                        parse_special_tokens: $parse_special_tokens,
                        auto_chat_template: $auto_chat_template,
                        model_inference: $model_inference
                    )
                    .padding(.horizontal, 10)
                    .tag(1)

                    SamplingSettingsView(
                        model_sampling: $model_sampling,
                        model_samplings: $model_samplings,
                        model_temp: $model_temp,
                        model_top_k: $model_top_k,
                        model_top_p: $model_top_p,
                        model_min_p: $model_min_p,
                        model_repeat_last_n: $model_repeat_last_n,
                        model_repeat_penalty: $model_repeat_penalty,
                        mirostat: $mirostat,
                        mirostat_tau: $mirostat_tau,
                        mirostat_eta: $mirostat_eta,
                        tfs_z: $tfs_z,
                        typical_p: $typical_p,
                        grammar: $grammar,
                        model_inference: $model_inference,
                        grammars_previews: $grammars_previews
                    )
                    .padding(.horizontal, 10)
                    .tag(2)

                    RagSettingsView(
                        ragDir: "documents/" + (self.chat_name.isEmpty ? "tmp_chat" : self.chat_name),
                        chunkSize: $chunkSize,
                        chunkOverlap: $chunkOverlap,
                        currentModel: $currentModel,
                        comparisonAlgorithm: $comparisonAlgorithm,
                        chunkMethod: $chunkMethod,
                        ragTop: $ragTop
                    )
                    .padding(.horizontal, 10)
                    .tag(4)

                    if edit_chat_dialog {
                        DocsView(
                            docsDir: "documents/" + (self.chat_name.isEmpty ? "tmp_chat" : self.chat_name) + "/docs",
                            ragDir: "documents/" + (self.chat_name.isEmpty ? "tmp_chat" : self.chat_name),
                            chunkSize: $chunkSize,
                            chunkOverlap: $chunkOverlap,
                            currentModel: $currentModel,
                            comparisonAlgorithm: $comparisonAlgorithm,
                            chunkMethod: $chunkMethod
                        )
                        .padding(.horizontal, 10)
                        .tag(5)
                    }

                    ScrollView {
                        GroupBox(label: Text("chatSettings.section.other")) {
                            AdditionalSettingsView(
                                save_load_state: $save_load_state,
                                save_as_template_name: $save_as_template_name,
                                chat_style: $chat_style,
                                chat_styles: $chat_styles,
                                get_chat_options_dict: get_chat_options_dict,
                                refresh_templates: refresh_templates
                            )
                        }
                        .padding(.horizontal, 10)
                        .padding(.bottom, 12)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .tag(3)
                }
                #if os(iOS)
                .tabViewStyle(.page(indexDisplayMode: .never))
                #endif
            }
        }
        #if os(macOS)
        .padding(.top, topSafeAreaInset())
        .padding(.bottom, bottomSafeAreaInset())
        #else
        .padding(.top, UIApplication.shared.keyWindow?.safeAreaInsets.top)
        .padding(.bottom, UIApplication.shared.keyWindow?.safeAreaInsets.bottom)
        #endif
        .sheet(isPresented: $showAppSettingsSheet, onDismiss: {
            models_previews = getFileListByExts(exts: [".gguf"]) ?? []
        }) {
            SettingsView(current_detail_view_name: .constant(nil), initialTabIndex: appSettingsTab)
        }
        .toolbar {
            ToolbarItemGroup(placement: .keyboard) {
                Spacer()
                Button("common.done") {
                    dismissKeyboard()
                }
            }
        }
    }
}

#if !os(macOS)
extension UIApplication {
    var keyWindow: UIWindow? {
        return self.connectedScenes
            .filter { $0.activationState == .foregroundActive }
            .first(where: { $0 is UIWindowScene })
            .flatMap({ $0 as? UIWindowScene })?.windows
            .first(where: \.isKeyWindow)
    }
}
#endif
