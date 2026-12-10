import Foundation
import Darwin
import SwiftUI
import UniformTypeIdentifiers
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA

enum MemoryMonitor {
    /// Возвращает реальный объём доступной приложению оперативной памяти (в байтах)
    /// с учётом Increased Memory Limit на iOS.
    static func availableMemoryBytes() -> UInt64 {
        #if os(iOS)
        return UInt64(os_proc_available_memory())
        #else
        return ProcessInfo.processInfo.physicalMemory
        #endif
    }

    /// Возвращает доступную память в мегабайтах для отображения в UI или проверки перед загрузкой GGUF
    static func availableMemoryMB() -> Int {
        return Int(availableMemoryBytes() / (1024 * 1024))
    }

    /// Проверяет, поместится ли модель заданного размера (в байтах) в память с запасом под KV-кэш
    static func canSafelyLoadModel(fileSizeBytes: UInt64, contextOverheadBytes: UInt64 = 384 * 1024 * 1024) -> Bool {
        let available = availableMemoryBytes()
        return available > (fileSizeBytes + contextOverheadBytes)
    }
}

let demo_model_name = "Pythia410m-V0-Instruct.Q6_K_split.gguf-00001-of-00004.gguf"

func parse_model_setting_template(template_path: String) -> ChatSettingsTemplate {
    var tmp_template: ChatSettingsTemplate = ChatSettingsTemplate()
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: template_path), options: .mappedIfSafe)
        let jsonResult = try JSONSerialization.jsonObject(with: data, options: .mutableLeaves)
        guard let jsonResult_dict = jsonResult as? Dictionary<String, AnyObject> else {
            return tmp_template
        }
        if let templateName = jsonResult_dict["template_name"] as? String {
            tmp_template.template_name = templateName
        } else {
            tmp_template.template_name = (template_path as NSString).lastPathComponent
        }
        if let val = jsonResult_dict["model_inference"] as? String { tmp_template.inference = val }
        if let val = jsonResult_dict["skip_tokens"] as? String { tmp_template.skip_tokens = val }
        if let val = jsonResult_dict["prompt_format"] as? String { tmp_template.prompt_format = val }
        if let val = jsonResult_dict["reverse_prompt"] as? String { tmp_template.reverse_prompt = val }
        if let val = jsonResult_dict["context"] as? Int32 { tmp_template.context = val }
        if let val = jsonResult_dict["use_metal"] as? Bool { tmp_template.use_metal = val }
        if let val = jsonResult_dict["use_clip_metal"] as? Bool { tmp_template.use_clip_metal = val }
        if let val = jsonResult_dict["n_batch"] as? Int32 { tmp_template.n_batch = val }
        if let val = jsonResult_dict["numberOfThreads"] as? Int32 { tmp_template.numberOfThreads = val }
        if let val = jsonResult_dict["temp"] as? Double { tmp_template.temp = Float(val) }
        if let val = jsonResult_dict["top_k"] as? Int32 { tmp_template.top_k = val }
        if let val = jsonResult_dict["top_p"] as? Double { tmp_template.top_p = Float(val) }
        if let val = jsonResult_dict["min_p"] as? Double { tmp_template.min_p = Float(val) }
        if let val = jsonResult_dict["repeat_penalty"] as? Double { tmp_template.repeat_penalty = Float(val) }
        if let val = jsonResult_dict["repeat_last_n"] as? Int32 { tmp_template.repeat_last_n = val }
        if let val = jsonResult_dict["mirostat"] as? Int32 { tmp_template.mirostat = val }
        if let val = jsonResult_dict["mirostat_tau"] as? Double { tmp_template.mirostat_tau = Float(val) }
        if let val = jsonResult_dict["mirostat_eta"] as? Double { tmp_template.mirostat_eta = Float(val) }
        if let val = jsonResult_dict["tfs_z"] as? Double { tmp_template.tfs_z = Float(val) }
        if let val = jsonResult_dict["typical_p"] as? Double { tmp_template.typical_p = Float(val) }
        if let val = jsonResult_dict["grammar"] as? String { tmp_template.grammar = val }
        if let val = jsonResult_dict["add_bos_token"] as? Bool { tmp_template.add_bos_token = val }
        if let val = jsonResult_dict["add_eos_token"] as? Bool { tmp_template.add_eos_token = val }
        if let val = jsonResult_dict["parse_special_tokens"] as? Bool { tmp_template.parse_special_tokens = val }
        if let val = jsonResult_dict["mlock"] as? Bool {
            #if os(iOS)
            tmp_template.mlock = false
            #else
            tmp_template.mlock = val
            #endif
        }
        if let val = jsonResult_dict["mmap"] as? Bool { tmp_template.mmap = val }
        if let val = jsonResult_dict["flash_attn"] as? Bool { tmp_template.flash_attn = val }
        if let val = jsonResult_dict["kv_cache_type"] as? String { tmp_template.kv_cache_type = val }
        if let val = jsonResult_dict["auto_chat_template"] as? Bool { tmp_template.auto_chat_template = val }
    } catch {
        print(error)
    }
    return tmp_template
}

func getCurrentModelFromStr(_ modelStr: String) -> EmbeddingModelType {
    switch modelStr {
    case "minilmMultiQA":
        return EmbeddingModelType.minilmMultiQA
    case "distilbert":
        return EmbeddingModelType.distilbert
    case "minilmAll":
        return EmbeddingModelType.minilmAll
    default:
        return EmbeddingModelType.minilmMultiQA
    }
}

func getComparisonAlgorithmFromStr(_ modelStr: String) -> SimilarityMetricType {
    switch modelStr {
    case "dotproduct":
        return SimilarityMetricType.dotproduct
    case "cosine":
        return SimilarityMetricType.cosine
    case "euclidian":
        return SimilarityMetricType.euclidian
    default:
        return SimilarityMetricType.dotproduct
    }
}

func getChunkMethodFromStr(_ modelStr: String) -> TextSplitterType {
    switch modelStr {
    case "token":
        return TextSplitterType.token
    case "character":
        return TextSplitterType.character
    case "recursive":
        return TextSplitterType.recursive
    default:
        return TextSplitterType.recursive
    }
}

func getFileURLFormPathStr(dir: String, filename: String) -> URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent(dir).appendingPathComponent(filename)
}

func get_model_setting_templates() -> [ChatSettingsTemplate] {
    var model_setting_templates: [ChatSettingsTemplate] = []
    model_setting_templates.append(ChatSettingsTemplate())
    do {
        let fileManager = FileManager.default
        if let resPath = Bundle.main.resourcePath {
            let templates_path = resPath.appending("/model_setting_templates")
            if let template_files = try? fileManager.contentsOfDirectory(atPath: templates_path) {
                for template_file in template_files where template_file.hasSuffix(".json") {
                    model_setting_templates.append(parse_model_setting_template(template_path: templates_path + "/" + template_file))
                }
            }
        }
        if let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first {
            let user_templates_path = documentsPath.appendingPathComponent("model_setting_templates")
            try fileManager.createDirectory(at: user_templates_path, withIntermediateDirectories: true, attributes: nil)
            let user_template_files = try fileManager.contentsOfDirectory(atPath: user_templates_path.path)
            for template_file in user_template_files where template_file.hasSuffix(".json") {
                model_setting_templates.append(parse_model_setting_template(template_path: user_templates_path.path + "/" + template_file))
            }
        }
    } catch {
        print(error)
    }
    return model_setting_templates
}

public func getChatInfo(_ chat_fname: String) -> Dictionary<String, AnyObject>? {
    let trimmedName = chat_fname.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmedName.isEmpty, trimmedName != "Not selected" else {
        return nil
    }
    let fileManager = FileManager.default
    guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
        return nil
    }
    let chatsDir = documentsPath.appendingPathComponent("chats")
    let candidateNames: [String] = trimmedName.hasSuffix(".json")
        ? [trimmedName]
        : [trimmedName + ".json", trimmedName]

    for candidate in candidateNames {
        let path = chatsDir.appendingPathComponent(candidate).path
        guard fileManager.fileExists(atPath: path) else { continue }
        do {
            let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
            let jsonResult = try JSONSerialization.jsonObject(with: data, options: .mutableLeaves)
            if let jsonResult_dict = jsonResult as? Dictionary<String, AnyObject> {
                return jsonResult_dict
            }
        } catch {
            print("getChatInfo error (\(candidate)): \(error)")
        }
    }
    return nil
}

public func duplicateChat(_ chat: Dictionary<String, String>) -> Bool {
    guard let chatFile = chat["chat"], var chat_info = getChatInfo(chatFile) else {
        return false
    }
    let title = (chat_info["title"] as? String ?? "Chat_Title") + "_2"
    chat_info["title"] = title as AnyObject
    return CreateChat(chat_info)
}

public func deleteChats(_ chats: [Dictionary<String, String>]) -> Bool {
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return false
        }
        let destinationURL = documentsPath.appendingPathComponent("chats")
        
        for chat in chats {
            if let chatFile = chat["chat"] {
                let normalizedFile = chatFile.hasSuffix(".json") ? chatFile : (chatFile + ".json")
                let path = destinationURL.appendingPathComponent(normalizedFile)
                try fileManager.removeItem(at: path)
            }
        }
        return true
    } catch {
        print(error)
    }
    return false
}

public func removeFile(_ files: [Dictionary<String, String>], dest: String = "models") -> Bool {
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return false
        }
        let destinationURL = documentsPath.appendingPathComponent(dest)
        
        for file in files {
            if let fileName = file["file_name"] {
                let path = destinationURL.appendingPathComponent(fileName)
                try fileManager.removeItem(at: path)
            }
        }
        return true
    } catch {
        print(error)
    }
    return false
}

func fileSize(fromPath path: String) -> UInt64? {
    do {
        let size = try FileManager.default.attributesOfItem(atPath: path)[FileAttributeKey.size]
        return size as? UInt64
    } catch {
        print("File size error: \(error)")
        return nil
    }
}

public func get_model_info(_ model_path: String, full: Bool = false) -> Dictionary<String, AnyObject> {
    var full_path: String? = model_path
    if !full {
        full_path = get_path_by_short_name(model_path, dest: "models")
    }
    let model_size: UInt64 = fileSize(fromPath: full_path ?? "") ?? 0
    return ["model_size": model_size as AnyObject]
}

public func is_first_run() -> Bool {
    let fileManager = FileManager.default
    let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first
    let destinationURL = documentsPath?.appendingPathComponent("models")
    if fileManager.fileExists(atPath: destinationURL?.path ?? "") {
        return false
    }
    return true
}

public func create_demo_chat() {
    do {
        guard let demo_chat_res_path = Bundle.main.resourcePath?.appending("/demo_chat.json"),
              let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return
        }
        let destinationURL = documentsPath.appendingPathComponent("chats")
        try FileManager.default.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        FileManager.default.secureCopyItem(at: URL(fileURLWithPath: demo_chat_res_path), to: URL(fileURLWithPath: destinationURL.path + "/demo_chat.json"))
    } catch {
        print(error)
    }
}

public func get_chats_list() -> [Dictionary<String, String>]? {
    var res: [Dictionary<String, String>] = []
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return res
        }
        let destinationURL = documentsPath.appendingPathComponent("chats")
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let files = try fileManager.contentsOfDirectory(at: destinationURL, includingPropertiesForKeys: [.contentModificationDateKey], options: .skipsHiddenFiles).sorted(by: {
            let date0 = (try? $0.promisedItemResourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let date1 = (try? $1.promisedItemResourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return date0.compare(date1) == .orderedDescending
        })
        for chatfile_url in files {
            let chatfile = chatfile_url.lastPathComponent
            if chatfile.hasSuffix(".json") {
                guard let info = getChatInfo(chatfile) else {
                    continue
                }
                let title = (info["title"] as? String) ?? chatfile
                let icon = (info["icon"] as? String) ?? "ava0"
                var model = ""
                var message = ""
                var m_size: UInt64 = 0
                
                if let inf = info["model_inference"] as? String {
                    message = inf
                }
                if let ctx = info["context"] as? Int32 {
                    message += " ctx:" + ctx.description
                }
                if let mdl = info["model"] as? String {
                    model = mdl
                    let model_info = get_model_info(model)
                    m_size = (model_info["model_size"] as? UInt64) ?? 0
                }
                var mmodal = "0"
                if let clip = info["clip_model"] as? String, clip.hasSuffix(".gguf") {
                    mmodal = "1"
                }
                
                let tmp_chat_info = [
                    "title": title,
                    "icon": icon,
                    "message": message,
                    "time": "10:30 AM",
                    "model": model,
                    "chat": chatfile,
                    "mmodal": mmodal,
                    "model_size": String(format: "%.2f", Double(m_size) / (1024 * 1024 * 1024)),
                    "chat_style": info["chat_style"] as? String ?? "DocC"
                ]
                res.append(tmp_chat_info)
            }
        }
        return res
    } catch {
        print(error)
    }
    return res
}

public func get_state_path_by_chat_name(_ chat_name: String) -> String? {
    let cleanName = chat_name.replacingOccurrences(of: ".json", with: "")
    guard var state_path = get_path_by_short_name(cleanName, dest: "cache/chat_states", check_exist: false) else {
        return nil
    }
    state_path += ".bin"
    return state_path
}

public func rename_file(_ old_fname: String, _ new_fname: String, _ dir: String) -> Bool {
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return false
        }
        let destinationURL = documentsPath.appendingPathComponent(dir)
        let old_path = destinationURL.appendingPathComponent(old_fname)
        let new_path = destinationURL.appendingPathComponent(new_fname)
        try fileManager.moveItem(at: old_path, to: new_path)
        return true
    } catch {
        print(error)
    }
    return false
}

public func getExtIcon(_ ext: String) -> String {
    switch ext.lowercased() {
    case "pdf":
        return "doc.text"
    default:
        return "square.stack.3d.up.fill"
    }
}

public func getFileListByExts(dir: String = "models", exts: [String]) -> [Dictionary<String, String>]? {
    var res: [Dictionary<String, String>] = []
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return res
        }
        let destinationURL = documentsPath.appendingPathComponent(dir)
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let files = try fileManager.contentsOfDirectory(at: destinationURL, includingPropertiesForKeys: [.contentModificationDateKey], options: .skipsHiddenFiles).sorted(by: {
            let date0 = (try? $0.promisedItemResourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            let date1 = (try? $1.promisedItemResourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            return date0.compare(date1) == .orderedDescending
        })
        if dir == "models" {
            res.append(["icon": "shippingbox.fill", "file_name": "[DEMO].gguf", "description": ""])
        }
        
        for modelfile in files {
            for ext in exts {
                if modelfile.lastPathComponent.hasSuffix(ext) {
                    let icon = getExtIcon(ext)
                    let tmp_chat_info = ["icon": icon, "file_name": modelfile.lastPathComponent, "description": ""]
                    res.append(tmp_chat_info)
                }
            }
        }
        return res
    } catch {
        print(error)
    }
    return res
}

public func get_grammar_path_by_name(_ grammar_name: String) -> String? {
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let destinationURL = documentsPath.appendingPathComponent("grammars")
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let path = destinationURL.appendingPathComponent(grammar_name).path
        return fileManager.fileExists(atPath: path) ? path : nil
    } catch {
        print(error)
    }
    return nil
}

public func get_grammars_list() -> [String]? {
    var res: [String] = ["<None>"]
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return res
        }
        let destinationURL = documentsPath.appendingPathComponent("grammars")
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let files = try fileManager.contentsOfDirectory(atPath: destinationURL.path)
        for gbnf_file in files where gbnf_file.hasSuffix(".gbnf") {
            res.append(gbnf_file)
        }
        return res
    } catch {
        print(error)
    }
    return res
}

var exclude_from_settings_template_keys = [
    "lora_adapters",
    "model",
    "clip_model",
    "title",
    "icon",
    "model_settings_template",
    "chat_style"
]

func CreateChat(_ in_options: Dictionary<String, Any>, edit_chat_dialog: Bool = false, chat_name: String = "", save_as_template: Bool = false) -> Bool {
    do {
        var options: Dictionary<String, Any> = [:]
        for (key, value) in in_options {
            if !save_as_template {
                options[key] = value
            } else if !exclude_from_settings_template_keys.contains(key) {
                options[key] = value
            }
        }
        let fileManager = FileManager.default
        let jsonData = try JSONSerialization.data(withJSONObject: options, options: .prettyPrinted)
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return false
        }
        let target_dir = save_as_template ? "model_setting_templates" : "chats"
        let destinationURL = documentsPath.appendingPathComponent(target_dir)
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let salt = "_" + String(Int(Date().timeIntervalSince1970))
        var fname = ""
        if edit_chat_dialog && !chat_name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let trimmed = chat_name.trimmingCharacters(in: .whitespacesAndNewlines)
            fname = trimmed.hasSuffix(".json") ? trimmed : (trimmed + ".json")
        } else {
            let rawTitle = ((options["title"] as? String) ?? "Chat").trimmingCharacters(in: .whitespacesAndNewlines)
            let safeTitle = rawTitle.isEmpty ? "Chat" : rawTitle
            fname = safeTitle + salt + ".json"
        }
        if save_as_template {
            let trimmed = chat_name.trimmingCharacters(in: .whitespacesAndNewlines)
            fname = trimmed.hasSuffix(".json") ? trimmed : (trimmed + ".json")
        }
        let path = destinationURL.appendingPathComponent(fname)
        try jsonData.write(to: path)
        return true
    } catch {
        print(error)
    }
    return false
}

func GetFileNameWithoutExt(fileName: String) -> String {
    var components = fileName.components(separatedBy: ".")
    if components.count > 1 {
        components.removeLast()
        return components.joined(separator: ".")
    } else {
        return fileName
    }
}

#if os(macOS)
func save_image_from_library_to_cache(_ image: NSImage?) -> String? {
    do {
        guard let image = image,
              let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let destinationURL = documentsPath.appendingPathComponent("cache/images")
        try FileManager.default.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let salt = "_" + String(Int(Date().timeIntervalSince1970))
        let fileName = "im" + salt + ".jpg"
        let fileURL = destinationURL.appendingPathComponent(fileName)
        guard let resized_img = image.resizeMaintainingAspectRatio(withSize: NSSize(width: 1024, height: 1024)),
              let tiff = resized_img.tiffRepresentation,
              let imageRepresentation = NSBitmapImageRep(data: tiff),
              let jpegData = imageRepresentation.representation(using: .jpeg, properties: [:]) else {
            return nil
        }
        try jpegData.write(to: fileURL)
        return fileName
    } catch {
        print("error:", error)
    }
    return nil
}
#endif

#if os(iOS)
func save_image_from_library_to_cache(_ image: UIImage?) -> String? {
    do {
        guard let image = image,
              let documentsPath = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let destinationURL = documentsPath.appendingPathComponent("cache/images")
        try FileManager.default.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let salt = "_" + String(Int(Date().timeIntervalSince1970))
        let fileName = "im" + salt + ".jpg"
        let fileURL = destinationURL.appendingPathComponent(fileName)
        let dimension: CGFloat = 1024
        let resized = image.resizeWithScaleAspectFitMode(to: dimension, resizeFramework: .accelerate)
        if let data = resized?.jpegData(compressionQuality: 1),
           !FileManager.default.fileExists(atPath: fileURL.path) {
            try data.write(to: fileURL)
            return fileName
        }
    } catch {
        print("error:", error)
    }
    return nil
}
#endif

func get_path_by_short_name(_ short_name: String, dest: String = "models", check_exist: Bool = true) -> String? {
    let trimmed = short_name.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return nil }
    do {
        var path = ""
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        if trimmed.hasPrefix("/") && fileManager.fileExists(atPath: trimmed) {
            return trimmed
        }
        if dest == "models" && trimmed == "[DEMO].gguf" {
            path = Bundle.main.resourcePath?.appending("/" + demo_model_name) ?? ""
        } else {
            let destinationURL = documentsPath.appendingPathComponent(dest)
            try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
            let fileNameOnly = URL(fileURLWithPath: trimmed).lastPathComponent
            path = destinationURL.appendingPathComponent(fileNameOnly).path
        }
        if !check_exist || fileManager.fileExists(atPath: path) {
            return path
        } else {
            return nil
        }
    } catch {
        print(error)
    }
    return nil
}

struct DownloadModelInfo: Decodable, Hashable {
    let name: String?
    let models: [Dictionary<String, String>]?
}

func get_downloadble_models(_ fname: String) -> [DownloadModelInfo]? {
    var res: [DownloadModelInfo] = []
    do {
        guard let resPath = Bundle.main.resourcePath else { return [] }
        let downloadable_models_json_path = resPath.appending("/" + fname)
        let data = try Data(contentsOf: URL(fileURLWithPath: downloadable_models_json_path), options: .mappedIfSafe)
        let jsonResult = try JSONSerialization.jsonObject(with: data, options: .mutableLeaves)
        guard let jsonResult_dict = jsonResult as? [Dictionary<String, Any>] else {
            return []
        }
        for row in jsonResult_dict {
            let tmp_info = DownloadModelInfo(name: row["name"] as? String, models: row["models"] as? [Dictionary<String, String>])
            res.append(tmp_info)
        }
        return res
    } catch {
        print(error)
    }
    return res
}

func load_chat_history(_ fname: String) -> [Message]? {
    var res: [Message] = []
    do {
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return []
        }
        let destinationURL = documentsPath.appendingPathComponent("history")
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let path = destinationURL.appendingPathComponent(fname).path
        let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
        let jsonResult = try JSONSerialization.jsonObject(with: data, options: .mutableLeaves)
        guard let jsonResult_dict = jsonResult as? [Dictionary<String, String>] else {
            return []
        }
        for row in jsonResult_dict {
            var tmp_msg = Message(sender: .system, text: "", tok_sec: 0)
            if let idStr = row["id"], let uuid = UUID(uuidString: idStr) {
                tmp_msg.id = uuid
            }
            if let header = row["header"] {
                tmp_msg.header = header
            }
            if let text = row["text"] {
                tmp_msg.text = text
            }
            if let stateStr = row["state"], let colonIdx = stateStr.firstIndex(of: ":"), let endIdx = stateStr.firstIndex(of: ")") {
                let b_ind = stateStr.index(colonIdx, offsetBy: 2)
                if b_ind < endIdx {
                    let val = stateStr[b_ind..<endIdx]
                    tmp_msg.state = .predicted(totalSecond: Double(val) ?? 0)
                } else {
                    tmp_msg.state = .typed
                }
            } else {
                tmp_msg.state = .typed
            }
            if row["sender"] == "user" {
                tmp_msg.sender = .user
                tmp_msg.state = .typed
            }
            if row["sender"] == "user_rag" {
                tmp_msg.sender = .user_rag
                tmp_msg.state = .typed
            }
            tmp_msg.tok_sec = Double(row["tok_sec"] ?? "") ?? 0
            tmp_msg.attachment_type = row["attachment_type"]
            tmp_msg.attachment = row["attachment"]
            res.append(tmp_msg)
        }
    } catch {
        print(error)
    }
    return res
}

func GetRagDirRelPath(chat_name: String) -> String {
    return "documents/" + (chat_name.isEmpty ? "tmp_chat" : chat_name)
}

func CopyFileToSandbox(url: URL, dest: String = "models") -> String? {
    let hasAccess = url.startAccessingSecurityScopedResource()
    defer {
        if hasAccess {
            url.stopAccessingSecurityScopedResource()
        }
    }
    do {
        let fileName = url.lastPathComponent
        let fileManager = FileManager.default
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let destinationURL = documentsPath.appendingPathComponent(dest)
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let actualPath = destinationURL.appendingPathComponent(fileName)
        if actualPath.standardizedFileURL == url.standardizedFileURL || fileManager.fileExists(atPath: actualPath.path) {
            return actualPath.lastPathComponent
        }
        try fileManager.copyItem(at: url, to: actualPath)
        return actualPath.lastPathComponent
    } catch {
        print("CopyFileToSandbox error: \(error.localizedDescription)")
        return nil
    }
}

func save_chat_history(_ messages_raw: [Message], _ fname: String) {
    do {
        let fileManager = FileManager.default
        var messages: [Dictionary<String, AnyObject>] = []
        for message in messages_raw {
            var tmp_msg: [String: AnyObject] = [
                "id": message.id.uuidString as AnyObject,
                "sender": String(describing: message.sender) as AnyObject,
                "state": String(describing: message.state) as AnyObject,
                "text": message.text as AnyObject,
                "tok_sec": String(message.tok_sec) as AnyObject
            ]
            if !message.header.isEmpty {
                tmp_msg["header"] = message.header as AnyObject
            }
            if let attachment = message.attachment {
                tmp_msg["attachment"] = attachment as AnyObject
            }
            if let attachmentType = message.attachment_type {
                tmp_msg["attachment_type"] = attachmentType as AnyObject
            }
            messages.append(tmp_msg)
        }
        let jsonData = try JSONSerialization.data(withJSONObject: messages, options: .prettyPrinted)
        guard let documentsPath = fileManager.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return
        }
        let destinationURL = documentsPath.appendingPathComponent("history")
        try fileManager.createDirectory(at: destinationURL, withIntermediateDirectories: true, attributes: nil)
        let path = destinationURL.appendingPathComponent(fname)
        try jsonData.write(to: path)
    } catch {
        print("Save history error \(error)")
    }
}

func clear_chat_history(_ messages_raw: [Message], _ fname: String) {
    save_chat_history(messages_raw, fname)
}

struct InputDoument: FileDocument {
    static var readableContentTypes: [UTType] { [.plainText] }
    var input: String
    
    init(input: String) {
        self.input = input
    }
    
    init(configuration: FileDocumentReadConfiguration) throws {
        guard let data = configuration.file.regularFileContents,
              let string = String(data: data, encoding: .utf8)
        else {
            throw CocoaError(.fileReadCorruptFile)
        }
        input = string
    }
    
    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        return FileWrapper(regularFileWithContents: input.data(using: .utf8) ?? Data())
    }
}
