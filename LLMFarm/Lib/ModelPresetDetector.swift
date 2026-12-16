//
//  LLMFarm/Lib/ModelPresetDetector.swift
//  LLMFarm
//

import Foundation
import Darwin

struct DetectedModelPreset {
    let familyName: String
    let templateName: String
    let promptFormat: String
    let reversePrompt: String
    let skipTokens: String
    let addBosToken: Bool
    let addEosToken: Bool
    let parseSpecialTokens: Bool
    let autoChatTemplate: Bool
    let temp: Float
    let topK: Int32
    let topP: Float
    let minP: Float
    let repeatPenalty: Float
    let repeatLastN: Int32
    let mirostat: Int32
    let recommendedContext: Int32
    let kvCacheType: String
    let supportsThinking: Bool
    let autoEnableThinking: Bool
    let supportsDraftMTP: Bool
    let draftNMax: Int32
    let draftPMin: Float
    let isVisionModel: Bool
}

enum ModelPresetDetector {

    static func deviceContextLength() -> Int32 {
        let physicalGB = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
        return physicalGB >= 10.5 ? 8192 : 4096
    }

    static func qwen3PromptFormat(enableThinking: Bool) -> String {
        if enableThinking {
            return "\n<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n"
        } else {
            return "\n<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        }
    }

    static func deepseekR1PromptFormat(enableThinking: Bool) -> String {
        if enableThinking {
            return "<｜User｜>{{prompt}}<｜Assistant｜>"
        } else {
            return "<｜User｜>{{prompt}}<｜Assistant｜><think>\n</think>\n"
        }
    }

    static func promptFormat(for preset: DetectedModelPreset, enableThinking: Bool) -> String {
        if preset.familyName == "DeepSeek R1" {
            return deepseekR1PromptFormat(enableThinking: enableThinking)
        }
        return qwen3PromptFormat(enableThinking: enableThinking)
    }

    static func hasMTPSupport(fileName: String, filePath: String? = nil) -> Bool {
        let lower = fileName.lowercased()
        if lower.contains("-mtp") || lower.contains("_mtp") || lower.contains(".mtp") {
            return true
        }
        guard let path = filePath, !path.isEmpty,
              let handle = FileHandle(forReadingAtPath: path) else {
            return false
        }
        defer { try? handle.close() }
        if let headerData = try? handle.read(upToCount: 65536),
           let ascii = String(data: headerData, encoding: .isoLatin1)?.lowercased() {
            if ascii.contains("nextn_predict_layers") || ascii.contains("qwen3next") || ascii.contains("mtp.") {
                return true
            }
        }
        return false
    }

    static func isSTEMReasoningModel(fileName: String) -> Bool {
        let lower = fileName.lowercased()
        return lower.contains("deepthought") || lower.contains("-stem") || lower.contains("_stem") || lower.contains("stem-")
    }

    /// Проверяет, находится ли в той же папке совместимый файл визуального проектора (`mmproj`) именно для этой модели
    static func hasCompanionMMProj(fileName: String, filePath: String? = nil) -> Bool {
        guard let path = filePath, !path.isEmpty else { return false }
        let modelURL = URL(fileURLWithPath: path)
        let folderURL = modelURL.deletingLastPathComponent()

        let quantSuffixes = [
            "-q4_k_m", "-q4_k_s", "-q4_0", "-q5_k_m", "-q5_k_s", "-q6_k",
            "-q8_0", "-iq4_xs", "-iq4_nl", "-iq3_xxs", "-f16", "-bf16"
        ]
        var normalizedBase = modelURL.deletingPathExtension().lastPathComponent.lowercased()
        for suffix in quantSuffixes {
            normalizedBase = normalizedBase.replacingOccurrences(of: suffix, with: "")
        }

        let modelTokens = Set(
            normalizedBase
                .components(separatedBy: CharacterSet.alphanumerics.union(CharacterSet(charactersIn: ".")).inverted)
                .filter { $0.count >= 3 && $0 != "gguf" && $0 != "instruct" && $0 != "chat" }
        )
        guard !modelTokens.isEmpty else { return false }

        guard let files = try? FileManager.default.contentsOfDirectory(atPath: folderURL.path) else {
            return false
        }

        return files.contains { item in
            let lower = item.lowercased()
            guard lower.contains("mmproj") && lower.hasSuffix(".gguf") else { return false }
            let projTokens = Set(
                lower
                    .replacingOccurrences(of: "mmproj", with: "")
                    .components(separatedBy: CharacterSet.alphanumerics.union(CharacterSet(charactersIn: ".")).inverted)
                    .filter { $0.count >= 3 && $0 != "gguf" && $0 != "f16" && $0 != "bf16" && $0 != "q8" }
            )
            let overlap = modelTokens.intersection(projTokens)
            return overlap.count >= min(2, modelTokens.count)
                || (normalizedBase.count >= 8 && lower.contains(String(normalizedBase.prefix(12))))
        }
    }

    /// Ищет в папке моделей совместимую сверхлёгкую черновую модель (0.5B–1.5B) того же семейства
    /// для спекулятивного декодирования на устройствах с 12 ГБ RAM (iPhone Air / Pro).
    static func findCompatibleDraftModel(for fileName: String, filePath: String? = nil) -> String? {
        guard deviceContextLength() >= 8192,
              let path = filePath, !path.isEmpty else {
            return nil
        }
        let mainURL = URL(fileURLWithPath: path)
        let mainNameLower = mainURL.lastPathComponent.lowercased()
        let folderURL = mainURL.deletingLastPathComponent()

        let draftSizeMarkers = ["0.5b", "0.6b", "1b", "1.5b", "draft"]
        guard !draftSizeMarkers.contains(where: { mainNameLower.contains($0) }) else {
            return nil
        }

        let familyPrefixes = ["qwen3", "qwen2.5", "qwen2", "llama-3", "llama3", "gemma-3", "gemma3", "deepseek"]
        let matchedFamily = familyPrefixes.first { mainNameLower.contains($0) }

        guard let files = try? FileManager.default.contentsOfDirectory(atPath: folderURL.path) else {
            return nil
        }

        let candidates = files.filter { item in
            let lower = item.lowercased()
            guard lower.hasSuffix(".gguf"),
                  lower != mainNameLower,
                  !lower.contains("mmproj") else {
                return false
            }
            let isSmallDraft = draftSizeMarkers.contains { lower.contains($0) }
            guard isSmallDraft else { return false }
            if let family = matchedFamily {
                return lower.contains(family)
            }
            return lower.contains("draft")
        }.sorted()

        guard let chosen = candidates.first else { return nil }
        return folderURL.appendingPathComponent(chosen).path
    }

    static func detect(
        from fileName: String,
        filePath: String? = nil,
        enableThinking: Bool? = nil
    ) -> DetectedModelPreset {
        let lower = fileName.lowercased()
        let deviceCtx = deviceContextLength()
        let hasCompanionVision = hasCompanionMMProj(fileName: fileName, filePath: filePath)
        let isVL = lower.contains("-vl") || lower.contains("_vl") || lower.contains("llava") || lower.contains("minicpm-v") || hasCompanionVision
        let detectedDraftPath = findCompatibleDraftModel(for: fileName, filePath: filePath)
        let isMTP = hasMTPSupport(fileName: fileName, filePath: filePath) || (detectedDraftPath != nil)
        let isSTEM = isSTEMReasoningModel(fileName: fileName)

        if isSTEM {
            let defaultThinking = isMTP || isSTEM
            let resolvedThinking = enableThinking ?? defaultThinking
            let stemFamily: String
            if isMTP && isVL {
                stemFamily = "STEM Vision (draft-mtp)"
            } else if isMTP {
                stemFamily = "STEM (draft-mtp)"
            } else if isVL {
                stemFamily = "STEM Vision"
            } else {
                stemFamily = "STEM Reasoning"
            }
            return DetectedModelPreset(
                familyName: stemFamily,
                templateName: "ChatML",
                promptFormat: qwen3PromptFormat(enableThinking: resolvedThinking),
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.35,
                topK: 20,
                topP: 0.90,
                minP: 0.02,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: true,
                autoEnableThinking: defaultThinking,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: isVL
            )
        }

        if lower.contains("qwq") {
            let resolvedThinking = enableThinking ?? true
            return DetectedModelPreset(
                familyName: "QwQ Reasoning",
                templateName: "ChatML",
                promptFormat: qwen3PromptFormat(enableThinking: resolvedThinking),
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.35,
                topK: 25,
                topP: 0.90,
                minP: 0.02,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: true,
                autoEnableThinking: true,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: false
            )
        }

        if lower.contains("qwen3") || lower.contains("qwen-3") {
            let isNonThinkingVariant = lower.contains("-instruct") || lower.contains("_instruct")
                || lower.contains("-coder") || lower.contains("_coder")
            let supportsThink = !isNonThinkingVariant
            let defaultThinking = supportsThink && (isMTP || lower.contains("thinking"))
            let resolvedThinking = supportsThink ? (enableThinking ?? defaultThinking) : false
            let promptFmt = supportsThink
                ? qwen3PromptFormat(enableThinking: resolvedThinking)
                : "\n<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n"

            let family: String
            if lower.contains("coder") {
                family = "Qwen 3 Coder"
            } else if isVL {
                family = "Qwen 3.5 VL"
            } else if isMTP {
                family = "Qwen 3.5 (MTP)"
            } else {
                family = isNonThinkingVariant ? "Qwen 3 Instruct" : "Qwen 3.5"
            }

            return DetectedModelPreset(
                familyName: family,
                templateName: "ChatML",
                promptFormat: promptFmt,
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: supportsThink ? 0.35 : 0.45,
                topK: 25,
                topP: 0.90,
                minP: isMTP ? 0.02 : 0.04,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: supportsThink,
                autoEnableThinking: defaultThinking,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: isVL
            )
        }

        if lower.contains("qwen2") || lower.contains("qwen-2") || lower.contains("qwen") {
            return DetectedModelPreset(
                familyName: isVL ? "Qwen 2.5 VL" : "Qwen 2.5",
                templateName: "ChatML",
                promptFormat: "\n<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n",
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.55,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: isVL
            )
        }

        let isDeepSeekR1 = lower.contains("deepseek-r1") || lower.contains("deepseek_r1")
            || (lower.contains("deepseek") && !lower.contains("coder") && !lower.contains("-v2") && !lower.contains("_v2") && !lower.contains("-v3") && !lower.contains("_v3"))
        if isDeepSeekR1 {
            let resolvedThinking = enableThinking ?? false
            return DetectedModelPreset(
                familyName: "DeepSeek R1",
                templateName: "DeepSeek R1",
                promptFormat: deepseekR1PromptFormat(enableThinking: resolvedThinking),
                reversePrompt: "<｜end▁of▁sentence｜>",
                skipTokens: "<｜begin▁of▁sentence｜>",
                addBosToken: true,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.45,
                topK: 30,
                topP: 0.90,
                minP: 0.02,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: true,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: false
            )
        }

        if lower.contains("llama-3") || lower.contains("llama3") || lower.contains("llama-4") || lower.contains("llama4") {
            return DetectedModelPreset(
                familyName: "Llama 3",
                templateName: "LLaMa3 Instruct",
                promptFormat: "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{{prompt}}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                reversePrompt: "<|eot_id|>",
                skipTokens: "<|begin_of_text|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.60,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: isVL
            )
        }

        if lower.contains("gemma") {
            let isGemma3 = lower.contains("gemma-3") || lower.contains("gemma3")
            let isGemma3Vision = isGemma3 && (lower.contains("4b") || lower.contains("12b") || lower.contains("27b") || isVL)
            return DetectedModelPreset(
                familyName: isGemma3 ? "Gemma 3" : "Gemma 2",
                templateName: "Gemma 2",
                promptFormat: "<start_of_turn>user\n{{prompt}}<end_of_turn>\n<start_of_turn>model\n",
                reversePrompt: "<end_of_turn>",
                skipTokens: "<end_of_turn>",
                addBosToken: true,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.60,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.10,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: isGemma3Vision
            )
        }

        if lower.contains("phi-3") || lower.contains("phi3") || lower.contains("phi-4") || lower.contains("phi4") {
            return DetectedModelPreset(
                familyName: lower.contains("phi-4") || lower.contains("phi4") ? "Phi 4" : "Phi 3.5",
                templateName: "Custom",
                promptFormat: "<|user|>\n{{prompt}}<|end|>\n<|assistant|>\n",
                reversePrompt: "<|end|>",
                skipTokens: "<|endoftext|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.55,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: isVL
            )
        }

        if lower.contains("smollm") {
            return DetectedModelPreset(
                familyName: "SmolLM2",
                templateName: "ChatML",
                promptFormat: "\n<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n",
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.55,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: false
            )
        }

        if lower.contains("mistral") || lower.contains("openhermes") || lower.contains("saiga") {
            let isChatML = lower.contains("openhermes") || lower.contains("saiga")
            return DetectedModelPreset(
                familyName: isChatML ? "ChatML" : "Mistral Instruct",
                templateName: isChatML ? "ChatML" : "Custom",
                promptFormat: isChatML
                    ? "\n<|im_start|>user\n{{prompt}}<|im_end|>\n<|im_start|>assistant\n"
                    : "[INST] {{prompt}} [/INST]",
                reversePrompt: isChatML ? "<|im_end|>" : "</s>",
                skipTokens: isChatML ? "<|im_start|>" : "<s>",
                addBosToken: !isChatML,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.60,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                autoEnableThinking: false,
                supportsDraftMTP: isMTP,
                draftNMax: isMTP ? 4 : 0,
                draftPMin: 0.75,
                isVisionModel: false
            )
        }

        return DetectedModelPreset(
            familyName: "Auto GGUF",
            templateName: "Custom",
            promptFormat: "{{prompt}}",
            reversePrompt: "",
            skipTokens: "",
            addBosToken: true,
            addEosToken: false,
            parseSpecialTokens: true,
            autoChatTemplate: true,
            temp: 0.60,
            topK: 40,
            topP: 0.9,
            minP: 0.05,
            repeatPenalty: 1.12,
            repeatLastN: 128,
            mirostat: 0,
            recommendedContext: deviceCtx,
            kvCacheType: "Q8_0",
            supportsThinking: false,
            autoEnableThinking: false,
            supportsDraftMTP: isMTP,
            draftNMax: isMTP ? 4 : 0,
            draftPMin: 0.75,
            isVisionModel: isVL
        )
    }
}
