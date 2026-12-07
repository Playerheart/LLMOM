//
//  LLMFarm/Lib/ChatMemoryManager.swift
//  LLMFarm
//

import Foundation
import NaturalLanguage

struct ChatMemoryTurn: Codable, Identifiable {
    let id: UUID
    let role: String // "user" | "assistant"
    let text: String
    let timestamp: Date
}

struct ChatMemoryRecord: Codable {
    var chatName: String
    var updatedAt: Date
    var activeTopicEntities: [String]
    var recentTurns: [ChatMemoryTurn]
}

/// Локальное персистентное хранилище контекстной памяти чата с использованием Apple NaturalLanguage (NLTagger)
/// для точного выделения именованных сущностей (персон, мест, организаций) без словесного мусора.
final class ChatMemoryManager {
    static let shared = ChatMemoryManager()

    private let lock = NSLock()
    private let maxRecentTurns = 8
    private let maxTopicEntities = 6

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
            return ChatMemoryRecord(chatName: chatName, updatedAt: Date(), activeTopicEntities: [], recentTurns: [])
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
            let entities = extractNamedEntities(from: clean)
            if !entities.isEmpty {
                record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: entities)
            }
        }
        record.updatedAt = Date()
        lock.lock()
        saveMemory(record)
        lock.unlock()
    }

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

        let extracted = extractNamedEntities(from: compact)
        if !extracted.isEmpty {
            record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: extracted)
        }
        record.updatedAt = Date()

        lock.lock()
        saveMemory(record)
        lock.unlock()
    }

    func recordAssistantTurn(chatName: String, text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !chatName.isEmpty, !trimmed.isEmpty else { return }

        var record = loadMemory(for: chatName)
        let compact = String(trimmed.prefix(750))

        record.recentTurns.append(ChatMemoryTurn(id: UUID(), role: "assistant", text: compact, timestamp: Date()))
        if record.recentTurns.count > maxRecentTurns {
            record.recentTurns.removeFirst(record.recentTurns.count - maxRecentTurns)
        }

        // Извлекаем сущности только из осмысленного ответа (не из отказа)
        let lower = compact.lowercased()
        let isRefusal = lower.contains("не упоминается в источниках") || lower.contains("нет информации в источниках")
        if !isRefusal {
            let extracted = extractNamedEntities(from: compact)
            if !extracted.isEmpty {
                record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: extracted)
            }
        }
        record.updatedAt = Date()

        lock.lock()
        saveMemory(record)
        lock.unlock()
    }

    func clearMemory(for chatName: String) {
        lock.lock()
        defer { lock.unlock() }
        guard let url = memoryFileURL(for: chatName) else { return }
        try? FileManager.default.removeItem(at: url)
    }

    /// Возвращает 1–2 главные сущности текущей темы разговора (например, «Биг-Бен», «Пушкин»)
    /// для разрешения местоимений и неполных вопросов («В каком году построено здание?», «Что означает это слово?»).
    func activeTopicHint(for chatName: String, excluding currentQuery: String) -> String {
        let record = loadMemory(for: chatName)
        let currentLower = currentQuery.lowercased()

        // Сначала ищем сущности в самом последнем обмене репликами (самый свежий фокус диалога)
        var turns = record.recentTurns
        if let last = turns.last, last.role == "user",
           last.text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == currentLower.trimmingCharacters(in: .whitespacesAndNewlines) {
            turns.removeLast()
        }

        if let lastAssistant = turns.last(where: { $0.role == "assistant" }) {
            let recentEntities = extractNamedEntities(from: lastAssistant.text)
                .filter { !currentLower.contains($0.lowercased()) }
            if !recentEntities.isEmpty {
                return recentEntities.prefix(2).joined(separator: " ")
            }
        }

        if let lastUser = turns.last(where: { $0.role == "user" }) {
            let userEntities = extractNamedEntities(from: lastUser.text)
                .filter { !currentLower.contains($0.lowercased()) }
            if !userEntities.isEmpty {
                return userEntities.prefix(2).joined(separator: " ")
            }
        }

        let fallback = record.activeTopicEntities
            .suffix(2)
            .filter { !currentLower.contains($0.lowercased()) }
        return fallback.joined(separator: " ")
    }

    /// Формирует историю диалога ТОЛЬКО при холодном старте (`nPast == 0`),
    /// чтобы не дублировать уже загруженный в KV-кэш контекст.
    func buildColdStartDialogueBlock(
        for chatName: String,
        excluding currentQuery: String,
        maxChars: Int = 1500
    ) -> String {
        let record = loadMemory(for: chatName)
        var turns = record.recentTurns
        if let last = turns.last, last.role == "user",
           last.text.trimmingCharacters(in: .whitespacesAndNewlines) == currentQuery.trimmingCharacters(in: .whitespacesAndNewlines) {
            turns.removeLast()
        }
        let recent = turns.suffix(6)
        guard !recent.isEmpty else { return "" }

        let lines = recent.map { turn in
            let label = (turn.role == "user") ? "Пользователь" : "Ассистент"
            return "\(label): \(String(turn.text.prefix(450)))"
        }
        let joined = "Предыдущие сообщения этого диалога:\n" + lines.joined(separator: "\n")
        if joined.count <= maxChars {
            return joined
        }
        return String(joined.suffix(maxChars))
    }

    // MARK: - Выделение именованных сущностей через Apple NaturalLanguage

    private func extractNamedEntities(from text: String) -> [String] {
        var entities: [String] = []

        // 1. Названия в кавычках («Евгений Онегин», «Биг-Бен»)
        let quotePatterns = ["«([^»]{2,45})»", "\"([^\"]{2,45})\""]
        for pattern in quotePatterns {
            if let regex = try? NSRegularExpression(pattern: pattern) {
                let nsText = text as NSString
                let matches = regex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
                for match in matches.prefix(2) where match.numberOfRanges > 1 {
                    let val = nsText.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                    if val.count >= 2 && !entities.contains(val) {
                        entities.append(val)
                    }
                }
            }
        }

        // 2. Именованные сущности (Персоны, Географические названия, Организации) через NLTagger
        let tagger = NLTagger(tagSchemes: [.nameType])
        tagger.string = text
        let options: NLTagger.Options = [.omitPunctuation, .omitWhitespace, .joinNames]
        let allowedTags: Set<NLTag> = [.personalName, .placeName, .organizationName]

        tagger.enumerateTags(in: text.startIndex..<text.endIndex, unit: .word, scheme: .nameType, options: options) { tag, tokenRange in
            if let tag = tag, allowedTags.contains(tag) {
                let entity = String(text[tokenRange]).trimmingCharacters(in: .whitespacesAndNewlines)
                if entity.count >= 3 && !entities.contains(where: { $0.lowercased() == entity.lowercased() }) {
                    entities.append(entity)
                }
            }
            return entities.count < 4
        }

        // 3. Дефисные имена собственные (например, Биг-Бен, Олд-Бейли, Санкт-Петербург)
        if let hyphenRegex = try? NSRegularExpression(pattern: "\\b[А-ЯЁA-Z][а-яёa-z]+-[А-ЯЁA-Zа-яёa-z]{2,}\\b") {
            let nsText = text as NSString
            let matches = hyphenRegex.matches(in: text, range: NSRange(location: 0, length: nsText.length))
            for match in matches.prefix(2) {
                let val = nsText.substring(with: match.range)
                if !entities.contains(where: { $0.lowercased() == val.lowercased() }) {
                    entities.insert(val, at: 0)
                }
            }
        }

        return Array(entities.prefix(4))
    }

    private func mergeEntities(existing: [String], newEntities: [String]) -> [String] {
        var result = existing
        for item in newEntities {
            if let idx = result.firstIndex(where: { $0.lowercased() == item.lowercased() }) {
                result.remove(at: idx)
            }
            result.append(item)
        }
        if result.count > maxTopicEntities {
            result.removeFirst(result.count - maxTopicEntities)
        }
        return result
    }
}
