import SwiftUI
import AppIntents
import SimilaritySearchKit
import SimilaritySearchKitDistilbert
import SimilaritySearchKitMiniLMAll
import SimilaritySearchKitMiniLMMultiQA
import llmfarm_core

@MainActor
func OneShortQuery(_ queryIn: String, _ chat: String, _ token_limit: Int? = nil,
                   img_path: String? = nil,
                   use_history: Bool = false,
                   useRag: Bool = false,
                   topRag: Int = 1,
                   forceCategory: PromptCategory? = nil) async -> String {
    var result: String = ""
    let aiChatModel = AIChatModel()
    defer {
        aiChatModel.stop_predict()
        aiChatModel.chat = nil
    }

    aiChatModel.chat_name = chat
    aiChatModel.ResetRAGUrl()
    var query = queryIn

    guard aiChatModel.load_model_by_chat_name_prepare(chat, in_text: query, attachment: nil) != nil else {
        return "Chat load error."
    }

    do {
        var previousUserQuery = ""
        var previousAssistantAnswer = ""
        let router = PromptRouter()

        if !use_history {
            aiChatModel.chat?.model?.contextParams.save_load_state = false
        } else {
            aiChatModel.messages = load_chat_history(chat + ".json") ?? []
            
            if let lastUserMsg = aiChatModel.messages.last(where: { $0.sender == .user }) {
                previousUserQuery = lastUserMsg.text
                router.seedTopicFromHistory(userQuery: previousUserQuery)
            }
            if let lastSysMsg = aiChatModel.messages.last(where: { $0.sender == .system }) {
                previousAssistantAnswer = lastSysMsg.text
            }

            let requestMessage = Message(
                sender: .user,
                state: .typed,
                text: query,
                tok_sec: 0,
                attachment: img_path,
                attachment_type: img_path != nil ? "img" : nil
            )
            aiChatModel.messages.append(requestMessage)
            aiChatModel.chat?.model?.contextParams.state_dump_path = get_state_path_by_chat_name(chat) ?? ""
        }

        let customSysPrompt = aiChatModel.chat?.model?.contextParams.system_prompt
        let routeResult = router.route(
            query: query,
            previousUserQuery: previousUserQuery,
            previousAssistantAnswer: previousAssistantAnswer,
            supplementalContext: "",
            customSystemPrompt: customSysPrompt,
            useRag: useRag
        )

        let activeCategory = forceCategory ?? routeResult.category
        let activeOverrides = forceCategory != nil
            ? PromptRouter.generationOverrides(for: activeCategory, query: query)
            : routeResult.generationOverrides

        let effectiveTokenLimit: Int
        if let explicitLimit = token_limit, explicitLimit > 0 {
            effectiveTokenLimit = explicitLimit
        } else {
            effectiveTokenLimit = Int(activeOverrides.maxTokens)
        }

        try aiChatModel.chat?.loadModel_sync()
        var system_prompt: String? = nil

        if let sysPrompt = aiChatModel.chat?.model?.contextParams.system_prompt, !sysPrompt.isEmpty {
            system_prompt = sysPrompt + "\n"
        } else {
            let routedSysPrompt = router.route(
                query: forceCategory == .textRewriteEdit ? "резюмируй текст" : query,
                previousUserQuery: previousUserQuery,
                previousAssistantAnswer: previousAssistantAnswer,
                supplementalContext: "",
                customSystemPrompt: nil,
                useRag: useRag,
                consumePendingStates: false
            ).systemPrompt
            if !routedSysPrompt.isEmpty {
                system_prompt = routedSysPrompt + "\n"
            }
        }

        aiChatModel.chat?.model?.parse_skip_tokens()

        if useRag {
            await aiChatModel.LoadRAGIndex(ragURL: aiChatModel.ragUrl)
            if let results = await searchIndexWithQuery(query: query, top: topRag) {
                query = SimilarityIndex.exportLLMPrompt(query: query, results: results)
            }
        }

        var current_output: String = ""
        var current_token_count = 0
        try ExceptionCather.catchException {
            do {
                _ = try aiChatModel.chat?.model?.Predict(
                    query,
                    { str, _ in
                        if !aiChatModel.check_stop_words(str, &current_output) {
                            return true
                        } else {
                            current_output += str
                        }
                        current_token_count += 1
                        if current_token_count >= effectiveTokenLimit {
                            return true
                        }
                        return false
                    },
                    system_prompt: system_prompt,
                    img_path: img_path
                )
            } catch {
                print(error)
            }
        }

        if use_history {
            let message = Message(sender: .system, text: current_output, tok_sec: 0)
            aiChatModel.messages.append(message)
            aiChatModel.save_chat_history_and_state()
        }
        result = current_output
    } catch {
        return "Chat load error."
    }
    return result
}
