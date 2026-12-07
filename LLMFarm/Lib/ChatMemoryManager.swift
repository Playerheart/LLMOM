//
//  LLMFarm/Lib/ChatMemoryManager.swift
//  LLMFarm
//

import Foundation

struct ChatMemoryTurn: Codable, Identifiable {
    let id: UUID
    let role: String // "user" | "assistant"
    let text: String
    let timestamp: Date
}

struct ChatMemoryRecord: Codable {
    var chatName: String
    var updatedAt: Date
    var keyFacts: [String]
    var recentTurns: [ChatMemoryTurn]
}

/// Локальное персистентное хранилище контекстной памяти в разбивке по каждому чату.
/// Хранит компактную историю чистых реплик и выжимку ключевых фактов в `Documents/documents/<chat_name>/memory.json`.
final class ChatMemoryManager {
    static let shared = ChatMemoryManager()

    private let lock = NSLock()
    private let maxRecentTurns = 8
    private let maxKeyFacts = 12

    private init() {}

    private func memoryFileURL(for chatName: String) -> URL? {
        let safeChatName = chatName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !safeChatName.isEmpty,
              let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
            return nil
        }
        let dir = docs.appendingPathComponent("documents").appendingPathComponent(safeChatName)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("memory.json")
    }

    func loadMemory(for chatName: String) -> ChatMemoryRecord {
        lock.lock()
        defer { lock.unlock() }

        guard let url = memoryFileURL(for: chatName),
              let data = try? Data(contentsOf: url),
              let record = try? JSONDecoder().decode(ChatMemoryRecord.self, from: data) else {
            return ChatMemoryRecord(chatName: chatName, updatedAt: Date(), keyFacts: [], recentTurns: [])
        }
        return record
    }

    private func saveMemory(_ record: ChatMemoryRecord) {
        guard let url = memoryFileURL(for: record.chatName),
              let data = try? JSONEncoder().encode(record) else {
            return
        }
        try? data.write(to: url, options: .atomic)
    }

    /// Синхронизирует память чата из массива сообщений (если `memory.json` ещё не создан или устарел).
    func syncFromMessagesIfNeeded(chatName: String, messages: [Message]) {
        guard !chatName.isEmpty else { return }
        var record = loadMemory(for: chatName)
        if !record.recentTurns.isEmpty || messages.isEmpty { return }

        let valid = messages.filter {
            ($0.sender == .user || $0.sender == .system)
            && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        for msg in valid.suffix(maxRecentTurns) {
            let role = (msg.sender == .user) ? "user" : "assistant"
            let clean = String(msg.text.trimmingCharacters(in: .whitespacesAndNewlines).prefix(650))
            record.recentTurns.append(ChatMemoryTurn(id: msg.id, role: role, text: clean, timestamp: Date()))
            if role == "user" {
                record.keyFacts = mergeFacts(existing: record.keyFacts, newFacts: extractFacts(from: clean))
            }
        }
        record.updatedAt = Date()
        lock.lock()
        saveMemory(record)
        lock.unlock()
    }

    /// Записывает чистую реплику пользователя и обновляет ключевые факты чата.
    func recordUserTurn(chatName: String, text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !chatName.isEmpty, !trimmed.isEmpty else { return }

        var record = loadMemory(for: chatName)
        let compact = String(trimmed.prefix(650))

        if record.recentTurns.last?.role == "user" && record.recentTurns.last?.text == compact {
            return
        }

        record.recentTurns.append(ChatMemoryTurn(id: UUID(), role: "user", text: compact, timestamp: Date()))
        if record.recentTurns.count > maxRecentTurns {
            record.recentTurns.removeFirst(record.recentTurns.count - maxRecentTurns)
        }

        let extracted = extractFacts(from: compact)
        if !extracted.isEmpty {
            record.keyFacts = mergeFacts(existing: record.keyFacts, newFacts: extracted)
        }
        record.updatedAt = Date()

        lock.lock()
        saveMemory(record)
        lock.unlock()
    }

    /// Записывает итоговый ответ ассистента в память чата и фиксирует упомянутые сущности/произведения.
    func recordAssistantTurn(chatName: String, text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !chatName.isEmpty, !trimmed.isEmpty else { return }

        var record = loadMemory(for: chatName)
        let compact = String(trimmed.prefix(750))

        record.recentTurns.append(ChatMemoryTurn(id: UUID(), role: "assistant", text: compact, timestamp: Date()))
        if record.recentTurns.count > maxRecentTurns {
            record.recentTurns.removeFirst(record.recentTurns.count - maxRecentTurns)
        }

        let extracted = extractFacts(from: compact)
        if !extracted.isEmpty {
            record.keyFacts = mergeFacts(existing: record.keyFacts, newFacts: extracted)
        }
        record.updatedAt = Date()

        lock.lock()
        saveMemory(record)
        lock.unlock()
    }

    /// Полностью очищает память конкретного чата (вызывается при нажатии «Очистить историю»).
    func clearMemory(for chatName: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let url = memoryFileURL(for: chatName) else { return }
        try? FileManager.default.removeItem(at: url)
    }

    /// Возвращает компактный текстовый контекст из последних реплик для обогащения коротких поисковых запросов.
    func recentContextKeywords(for chatName: String, excluding currentQuery: String) -> String {
        let record = loadMemory(for: chatName)
        var turns = record.recentTurns
        if let last = turns.last, last.role == "user",
           last.text.trimmingCharacters(in: .whitespacesAndNewlines) == currentQuery.trimmingCharacters(in: .whitespacesAndNewlines) {
            turns.removeLast()
        }
        let turnsPart = turns.suffix(4).map { String($0.text.prefix(220)) }.joined(separator: " ")
        let factsPart = record.keyFacts.suffix(4).joined(separator: " ")
        return "\(factsPart) \(turnsPart)".trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Формирует структурированный блок памяти чата для вставки в промпт,
    /// когда KV-кэш сброшен или при работе с внешними источниками (RAG/Web).
    func buildPromptMemoryBlock(
        for chatName: String,
        excluding currentQuery: String,
        includeFullRecentTurns: Bool,
        maxChars: Int = 1400
    ) -> String {
        let record = loadMemory(for: chatName)
        var sections: [String] = []

        if !record.keyFacts.isEmpty {
            sections.append("Ключевые темы и факты этого чата: " + record.keyFacts.joined(separator: "; "))
        }

        if includeFullRecentTurns {
            var turns = record.recentTurns
            if let last = turns.last, last.role == "user",
               last.text.trimmingCharacters(in: .whitespacesAndNewlines) == currentQuery.trimmingCharacters(in: .whitespacesAndNewlines) {
                turns.removeLast()
            }
            let recent = turns.suffix(6)
            if !recent.isEmpty {
                let dialogueLines = recent.map { turn in
                    let label = (turn.role == "user") ? "Пользователь" : "Ассистент"
                    return "\(label): \(String(turn.text.prefix(420)))"
                }
                sections.append("Недавние реплики диалога:\n" + dialogueLines.joined(separator: "\n"))
            }
        }

        let joined = sections.joined(separator: "\n")
        if joined.count <= maxChars {
            return joined
        }
        return String(joined.suffix(maxChars))
    }

    // MARK: - Извлечение ключевых сущностей и тем без лишних затрат на инференс

    private func extractFacts(from text: String) -> [String] {
        var found: [String] = []

        // 1. Названия в кавычках («...» или "...")
        let quotePatterns = ["«([^»]{2,45})»", "\"([^\"]{2,45})\""]
        for pattern in quotePatterns {
            if let regex = try? NSRegularExpression(pattern: pattern) {
                let nsText = text as NSString
                let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
                for match in matches.prefix(3) where match.numberOfRanges > 1 {
                    let val = nsText.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                    if val.count >= 2 && !found.contains(val) {
                        found.append("«\(val)»")
                    }
                }
            }
        }

        // 2. Имена собственные / фамилии (слова с заглавной буквы в середине текста, длиной >= 4)
        let tokens = text.components(separatedBy: CharacterSet.alphanumerics.inverted).filter { $0.count >= 4 }
        let skipCapitalized: Set<String> = [
            "Пользователь", "Ассистент", "Согласно", "Среди", "Когда", "Если", "Также",
            "Однако", "Поэтому", "Материалы", "Правила", "Сообщение", "Стихотворение", "Текст"
        ]
        for (idx, word) in tokens.enumerated() where idx > 0 {
            guard let first = word.first, first.isUppercase else { continue }
            if !skipCapitalized.contains(word) && !found.contains(word) {
                found.append(word)
            }
            if found.count >= 5 { break }
        }

        return found
    }

    private func mergeFacts(existing: [String], newFacts: [String]) -> [String] {
        var result = existing
        for fact in newFacts {
            if let idx = result.firstIndex(where: { $0.lowercased() == fact.lowercased() }) {
                result.remove(at: idx)
            }
            result.append(fact)
        }
        if result.count > maxKeyFacts {
            result.removeFirst(result.count - maxKeyFacts)
        }
        return result
    }
}
