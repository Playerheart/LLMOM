//
//  SummaryIntent.swift
//  LLMFarm
//

import Foundation
import AppIntents
import llmfarm_core

struct LLMSummaryIntent: AppIntent {
    static let title: LocalizedStringResource = "Summarize text"
    static let description: LocalizedStringResource = "Create text summary with LLM"
    
    @Parameter(title: "Token Limit (0 = Auto)", default: 0)
    var token_limit: Int

    @Parameter(title: "Use history", default: false)
    var use_history: Bool
    
    @Parameter(title: "Chat")
    var chat: ShortcutsChatEntity?
    
    @Parameter(title: "Query")
    var query: String?
    
    /// Define the method that the system calls when it triggers this event.
    @MainActor
    func perform() async throws -> some IntentResult & ReturnsValue<String> {

        var img_path: String? = nil

        if (query == nil) {
            return .result(value: "Query is empty.")
        }
        if (chat == nil) {
            return .result(value: "Please select chat.")
        }
        
        let trimmedQuery = query!.trimmingCharacters(in: .whitespacesAndNewlines) + "\n\n## Summary:\n"
        let limit: Int? = token_limit > 0 ? token_limit : nil
        
        let res = await OneShortQuery(
            trimmedQuery,
            chat!.chat,
            limit,
            img_path: img_path,
            use_history: use_history,
            forceCategory: .textRewriteEdit
        )
        return .result(value: res)
    }
}
