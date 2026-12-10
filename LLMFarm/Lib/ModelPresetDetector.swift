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
    let defaultThinkingEnabled: Bool
    let isVisionModel: Bool
    let supportsMTP: Bool
}

enum ModelPresetDetector {

    /// Определяет длину контекста строго по физической RAM устройства:
    /// 12 ГБ и выше (с учётом погрешности отчёта ядра > 10.5 ГБ) -> 8192,
    /// 8 ГБ и ниже -> 4096.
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

    /// Проверяет поддержку MTP (Multi-Token Prediction / draft-mtp) по имени файла
    /// и по наличию ключа `nextn_predict_layers` в заголовке локального GGUF-файла.
    static func hasMTPSupport(fileName: String) -> Bool {
        let lower = fileName.lowercased()
        if lower.contains("-mtp") || lower.contains("_mtp") || lower.contains(".mtp.") {
            return true
        }
        guard let fullPath = get_path_by_short_name(fileName),
              let handle = FileHandle(forReadingAtPath: fullPath) else {
            return false
        }
        defer { try? handle.close() }
        // Читаем первые 64 КБ заголовка GGUF, где хранятся строковые ключи метаданных
        let headerData = handle.readData(ofLength: 65_536)
        if let marker = "nextn_predict_layers".data(using: .utf8),
           headerData.range(of: marker) != nil {
            return true
        }
        return false
    }

    /// Автоматически определяет оптимальные параметры для выбранного файла модели.
    /// ВАЖНО: Если задан явный `promptFormat` с тегами разметки, `autoChatTemplate` ДОЛЖЕН быть `false`,
    /// иначе `llmfarm_core` оборачивает промпт в шаблон из метаданных GGUF повторно.
    static func detect(from fileName: String, enableThinking: Bool? = nil) -> DetectedModelPreset {
        let lower = fileName.lowercased()
        let deviceCtx = deviceContextLength()
        let isVL = lower.contains("-vl") || lower.contains("_vl") || lower.contains("llava") || lower.contains("minicpm-v")
        let mtpSupported = hasMTPSupport(fileName: fileName)

        let isDeepThought = lower.contains("deepthought")
        let isQwen35 = lower.contains("qwen3.5") || lower.contains("qwen3_5") || lower.contains("qwen-3.5")

        if isDeepThought || isQwen35 {
            let defaultThink = isDeepThought ? true : false
            let resolvedThink = enableThinking ?? defaultThink
            let family: String
            if isDeepThought {
                family = lower.contains("stem") ? "Qwen 3.5 DeepThought STEM" : "Qwen 3.5 DeepThought"
            } else {
                family = isVL ? "Qwen 3.5 VL" : "Qwen 3.5"
            }

            return DetectedModelPreset(
                familyName: family,
                templateName: "ChatML",
                promptFormat: qwen3PromptFormat(enableThinking: resolvedThink),
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.60,
                topK: 20,
                topP: 0.95,
                minP: 0.00,
                repeatPenalty: 1.05,
                repeatLastN: 64,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: true,
                defaultThinkingEnabled: defaultThink,
                isVisionModel: isVL,
                supportsMTP: mtpSupported
            )
        }

        if lower.contains("qwen3") || lower.contains("qwen-3") {
            let resolvedThink = enableThinking ?? false
            return DetectedModelPreset(
                familyName: isVL ? "Qwen 3 VL" : "Qwen 3",
                templateName: "ChatML",
                promptFormat: qwen3PromptFormat(enableThinking: resolvedThink),
                reversePrompt: "<|im_end|>",
                skipTokens: "<|im_start|>",
                addBosToken: false,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: resolvedThink ? 0.65 : 0.6,
                topK: 30,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: true,
                defaultThinkingEnabled: false,
                isVisionModel: isVL,
                supportsMTP: mtpSupported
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
                temp: 0.65,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                defaultThinkingEnabled: false,
                isVisionModel: isVL,
                supportsMTP: mtpSupported
            )
        }

        if lower.contains("deepseek") {
            let resolvedThink = enableThinking ?? false
            return DetectedModelPreset(
                familyName: "DeepSeek R1",
                templateName: "ChatML",
                promptFormat: resolvedThink
                    ? "<|User|>{{prompt}}<|Assistant|>"
                    : "<|User|>{{prompt}}<|Assistant|><think>\n</think>\n",
                reversePrompt: "<|end_of_sentence|>",
                skipTokens: "<|begin_of_sentence|>",
                addBosToken: true,
                addEosToken: false,
                parseSpecialTokens: true,
                autoChatTemplate: false,
                temp: 0.6,
                topK: 30,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: true,
                defaultThinkingEnabled: false,
                isVisionModel: false,
                supportsMTP: mtpSupported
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
                temp: 0.6,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                defaultThinkingEnabled: false,
                isVisionModel: isVL,
                supportsMTP: mtpSupported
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
                temp: 0.6,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.12,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                defaultThinkingEnabled: false,
                isVisionModel: isGemma3Vision,
                supportsMTP: mtpSupported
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
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                defaultThinkingEnabled: false,
                isVisionModel: isVL,
                supportsMTP: mtpSupported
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
                temp: 0.6,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                defaultThinkingEnabled: false,
                isVisionModel: false,
                supportsMTP: mtpSupported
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
                temp: 0.6,
                topK: 40,
                topP: 0.9,
                minP: 0.05,
                repeatPenalty: 1.15,
                repeatLastN: 128,
                mirostat: 0,
                recommendedContext: deviceCtx,
                kvCacheType: "Q8_0",
                supportsThinking: false,
                defaultThinkingEnabled: false,
                isVisionModel: false,
                supportsMTP: mtpSupported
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
            temp: 0.6,
            topK: 40,
            topP: 0.9,
            minP: 0.05,
            repeatPenalty: 1.15,
            repeatLastN: 128,
            mirostat: 0,
            recommendedContext: deviceCtx,
            kvCacheType: "Q8_0",
            supportsThinking: false,
            defaultThinkingEnabled: false,
            isVisionModel: isVL,
            supportsMTP: mtpSupported
        )
    }
}
