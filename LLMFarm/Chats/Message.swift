//
//  Message.swift
//  LLMFarm
//

import Foundation

struct Message: Identifiable, Equatable, Sendable {
    enum State: Equatable, Hashable, Sendable {
        case none
        case error
        case typed
        case predicting
        case predicted(totalSecond: Double)
    }

    enum Sender: Equatable, Hashable, Sendable {
        case user
        case user_rag
        case system
    }

    var id = UUID()
    var sender: Sender
    var state: State = .none
    var text: String
    var tok_sec: Double = 0
    var header: String = ""
    var attachment: String? = nil
    var attachment_type: String? = nil
    var is_markdown: Bool = false
    var tokens_count: Int = 0

    var hasAttachment: Bool {
        guard let attachment else { return false }
        return !attachment.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var isStreaming: Bool {
        if case .predicting = state {
            return true
        }
        return false
    }

    var isCompleted: Bool {
        if case .predicted = state {
            return true
        }
        return false
    }

    var isError: Bool {
        if case .error = state {
            return true
        }
        return false
    }
}
