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

    /// Проверяет, находится ли рядом с основной моделью файл визуального проектора (`mmproj`)
    static func hasCompanionMMProj(fileName: String, filePath: String? = nil) -> Bool {
        guard let path = filePath, !path.isEmpty else { return false }
        let modelURL = URL(fileURLWithPath: path)
        let folderURL = modelURL.deletingLastPathComponent()
        let basePrefix = modelURL.deletingPathExtension().lastPathComponent
            .replacingOccurrences(of: "-Q4_K_M", with: "", options: .caseInsensitive)
            .replacingOccurrences(of: "-Q8_0", with: "", options: .caseInsensitive)
            .lowercased()

        guard let files = try? FileManager.default.contentsOfDirectory(atPath: folderURL.path) else {
            return false
        }
        return files.contains { item in
            let lower = item.lowercased()
            return lower.contains("mmproj") && lower.hasSuffix(".gguf") && (lower.contains("qwen3.5") || lower.contains(basePrefix.prefix(12)))
        }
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
        let isMTP = hasMTPSupport(fileName: fileName, filePath: filePath)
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

        if lower.contains("qwen3") || lower.contains("qwen-3") {
            let defaultThinking = isMTP
            let resolvedThinking = enableThinking ?? defaultThinking
            return DetectedModelPreset(
                familyName: isVL ? "Qwen 3.5 VL" : (isMTP ? "Qwen 3.5 (MTP)" : "Qwen 3.5"),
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
                minP: isMTP ? 0.02 : 0.04,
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

        if lower.contains("deepseek") {
            let resolvedThinking = enableThinking ?? false
            return DetectedModelPreset(
                familyName: "DeepSeek R1",
                templateName: "ChatML",
                promptFormat: resolvedThinking
                    ? "<|User|>{{prompt}}<|Assistant|>"
                    : "<|User|>{{prompt}}<|Assistant|><think>\n</think>\n",
                reversePrompt: "<|end_of_sentence|>",
                skipTokens: "<|begin_of_sentence|>",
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
