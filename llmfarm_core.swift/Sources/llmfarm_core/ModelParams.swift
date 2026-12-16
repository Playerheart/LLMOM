import Foundation
import llama

public typealias ModelAndContextParams = ModelContextParams

public struct ModelContextParams {
    // Автоматически подхватывает тег релиза llama.cpp из Info.plist (прописывается в GitHub Actions)
    public static var currentCoreVersion: String {
        if let ver = Bundle.main.infoDictionary?["LLAMA_CORE_VERSION"] as? String, !ver.isEmpty {
            return ver
        }
        return "v1.2.0"
    }
    public var core_version: String = ModelContextParams.currentCoreVersion

    public var model_inference: String = "llama"
    public var context: Int32 = 4096
    public var n_batch: Int32 = 512
    public var n_ubatch: Int32 = 512
    public var n_predict: Int32 = -1
    public var numberOfThreads: Int32 = 0
    public var use_metal: Bool = true
    public var use_clip_metal: Bool = true
    public var n_gpu_layers: Int32 = 99
    public var mmap: Bool = true
    public var mlock: Bool = false
    public var flash_attn: Bool = true
    public var kv_cache_type: String = "Q8_0"

    public var system_prompt: String = ""
    public var prompt_format: String = "{{prompt}}"
    public var auto_chat_template: Bool = true
    public var reverse_prompt: [String] = []
    public var skip_tokens: [String] = []
    public var skip_tokens_str: String = ""

    public var add_bos_token: Bool = true
    public var add_eos_token: Bool = false
    public var parse_special_tokens: Bool = true

    public var grammar_path: String? = nil
    public var grammar_str: String? = nil
    public var clip_model_path: String? = nil
    public var lora_adapters: [[String: Any]] = []

    // Speculative Decoding (Draft model / Native MTP)
    public var draft_model_path: String? = nil
    public var draft_n_max: Int32 = 4
    public var draft_p_min: Float = 0.75
    public var use_mtp: Bool = true
    public var enable_native_mtp: Bool = false

    public var save_load_state: Bool = false
    public var state_dump_path: String = ""

    public init() {}
}

public struct ModelSampleParams {
    public var temp: Float = 0.7
    public var top_k: Int32 = 40
    public var top_p: Float = 0.9
    public var min_p: Float = 0.05
    public var typical_p: Float = 1.0
    public var tfs_z: Float = 1.0
    public var repeat_penalty: Float = 1.1
    public var repeat_last_n: Int32 = 64
    public var frequency_penalty: Float = 0.0
    public var presence_penalty: Float = 0.0
    public var mirostat: Int32 = 0
    public var mirostat_tau: Float = 5.0
    public var mirostat_eta: Float = 0.1
    public var seed: UInt32 = 0xFFFFFFFF

    public init() {}
}

public func get_model_context_param_by_config(_ config: [String: AnyObject]) -> ModelContextParams {
    var params = ModelContextParams()

    if let val = config["core_version"] as? String, !val.isEmpty {
        params.core_version = val
    }

    if let val = config["model_inference"] as? String { params.model_inference = val }
    if let val = config["context"] as? Int32 { params.context = max(val, 512) }
    else if let val = config["context"] as? Int { params.context = max(Int32(val), 512) }

    if let val = config["n_batch"] as? Int32 { params.n_batch = max(val, 32) }
    else if let val = config["n_batch"] as? Int { params.n_batch = max(Int32(val), 32) }

    if let val = config["n_ubatch"] as? Int32 { params.n_ubatch = max(val, 32) }
    else if let val = config["n_ubatch"] as? Int { params.n_ubatch = max(Int32(val), 32) }
    else { params.n_ubatch = params.n_batch }

    #if os(iOS)
    params.n_ubatch = min(params.n_ubatch, 256)
    #endif

    if let val = config["n_predict"] as? Int32 { params.n_predict = val }
    else if let val = config["n_predict"] as? Int { params.n_predict = Int32(val) }

    if let val = config["numberOfThreads"] as? Int32 { params.numberOfThreads = val }
    else if let val = config["numberOfThreads"] as? Int { params.numberOfThreads = Int32(val) }

    if let val = config["use_metal"] as? Bool {
        params.use_metal = val
        params.n_gpu_layers = val ? 99 : 0
    }
    if params.use_metal {
        if let layers = config["n_gpu_layers"] as? Int32 {
            params.n_gpu_layers = max(0, layers)
        } else if let layers = config["n_gpu_layers"] as? Int {
            params.n_gpu_layers = max(0, Int32(layers))
        }
    }

    if let val = config["use_clip_metal"] as? Bool { params.use_clip_metal = val }
    if let val = config["mmap"] as? Bool { params.mmap = val }

    #if os(iOS)
    params.mlock = false
    #else
    if let val = config["mlock"] as? Bool { params.mlock = val }
    #endif

    if let val = config["flash_attn"] as? Bool { params.flash_attn = val }
    if let val = config["kv_cache_type"] as? String { params.kv_cache_type = val }

    if let val = config["system_prompt"] as? String { params.system_prompt = val }
    if let val = config["prompt_format"] as? String { params.prompt_format = val }
    if let val = config["auto_chat_template"] as? Bool { params.auto_chat_template = val }

    if let val = config["reverse_prompt"] as? [String] {
        params.reverse_prompt = val
    } else if let val = config["reverse_prompt"] as? String, !val.isEmpty {
        params.reverse_prompt = val
            .components(separatedBy: ",")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    if let val = config["skip_tokens"] as? String {
        params.skip_tokens_str = val
    } else if let val = config["skip_tokens"] as? [String] {
        params.skip_tokens = val
    }

    if let val = config["add_bos_token"] as? Bool { params.add_bos_token = val }
    if let val = config["add_eos_token"] as? Bool { params.add_eos_token = val }
    if let val = config["parse_special_tokens"] as? Bool { params.parse_special_tokens = val }

    if let val = config["save_load_state"] as? Bool { params.save_load_state = val }
    if let val = config["state_dump_path"] as? String { params.state_dump_path = val }

    if let grammar = config["grammar_path"] as? String, !grammar.isEmpty, grammar != "<None>" {
        params.grammar_path = grammar
    }
    if let grammarStr = config["grammar_str"] as? String, !grammarStr.isEmpty {
        params.grammar_str = grammarStr
    }
    if let clip = config["clip_model"] as? String, !clip.isEmpty, clip != "<None>" {
        params.clip_model_path = clip
    }
    if let loras = config["lora_adapters"] as? [[String: Any]] {
        params.lora_adapters = loras
    }

    if let draft = config["draft_model"] as? String, !draft.isEmpty, draft != "<None>" {
        params.draft_model_path = draft
    } else if let draftPath = config["draft_model_path"] as? String, !draftPath.isEmpty, draftPath != "<None>" {
        params.draft_model_path = draftPath
    }
    if let dMax = config["draft_n_max"] as? Int32 { params.draft_n_max = dMax }
    else if let dMax = config["draft_n_max"] as? Int { params.draft_n_max = Int32(dMax) }

    if let dPMin = config["draft_p_min"] as? Double { params.draft_p_min = Float(dPMin) }
    else if let dPMin = config["draft_p_min"] as? Float { params.draft_p_min = dPMin }

    if let useMtp = config["use_mtp"] as? Bool { params.use_mtp = useMtp }
    if let nativeMtp = config["enable_native_mtp"] as? Bool { params.enable_native_mtp = nativeMtp }

    return params
}

public func get_model_sample_param_by_config(_ config: [String: AnyObject]) -> ModelSampleParams {
    var params = ModelSampleParams()

    if let val = config["temp"] as? Double { params.temp = Float(val) }
    else if let val = config["temp"] as? Float { params.temp = val }

    if let val = config["top_k"] as? Int32 { params.top_k = val }
    else if let val = config["top_k"] as? Int { params.top_k = Int32(val) }

    if let val = config["top_p"] as? Double { params.top_p = Float(val) }
    else if let val = config["top_p"] as? Float { params.top_p = val }

    if let val = config["min_p"] as? Double { params.min_p = Float(val) }
    else if let val = config["min_p"] as? Float { params.min_p = val }

    if let val = config["typical_p"] as? Double { params.typical_p = Float(val) }
    else if let val = config["typical_p"] as? Float { params.typical_p = val }

    if let val = config["tfs_z"] as? Double { params.tfs_z = Float(val) }
    else if let val = config["tfs_z"] as? Float { params.tfs_z = val }

    if let val = config["repeat_penalty"] as? Double { params.repeat_penalty = Float(val) }
    else if let val = config["repeat_penalty"] as? Float { params.repeat_penalty = val }

    if let val = config["repeat_last_n"] as? Int32 { params.repeat_last_n = val }
    else if let val = config["repeat_last_n"] as? Int { params.repeat_last_n = Int32(val) }

    if let val = config["frequency_penalty"] as? Double { params.frequency_penalty = Float(val) }
    else if let val = config["frequency_penalty"] as? Float { params.frequency_penalty = val }

    if let val = config["presence_penalty"] as? Double { params.presence_penalty = Float(val) }
    else if let val = config["presence_penalty"] as? Float { params.presence_penalty = val }

    if let val = config["mirostat"] as? Int32 { params.mirostat = val }
    else if let val = config["mirostat"] as? Int { params.mirostat = Int32(val) }

    if let val = config["mirostat_tau"] as? Double { params.mirostat_tau = Float(val) }
    else if let val = config["mirostat_tau"] as? Float { params.mirostat_tau = val }

    if let val = config["mirostat_eta"] as? Double { params.mirostat_eta = Float(val) }
    else if let val = config["mirostat_eta"] as? Float { params.mirostat_eta = val }

    if let val = config["seed"] as? UInt32 { params.seed = val }
    else if let val = config["seed"] as? Int, val >= 0 { params.seed = UInt32(val) }

    return params
}
