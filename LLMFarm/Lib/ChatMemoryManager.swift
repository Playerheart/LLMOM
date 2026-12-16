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
    var rollingSummary: String
    var recentTurns: [ChatMemoryTurn]
    var topicBoundaryTurnCount: Int?
    var activeCalculationSummary: String?
}

final class ChatMemoryManager {
    static let shared = ChatMemoryManager()

    private let lock = NSLock()
    private let ioQueue = DispatchQueue(label: "com.llmfarm.memory.io", qos: .utility)
    private var memoryCache: [String: ChatMemoryRecord] = [:]
    private let maxRecentTurns = 8
    private let maxTopicEntities = 6

    private static let quoteRegexes: [NSRegularExpression] = [
        "«([^»]{3,45})»",
        "\"([^\"]{3,45})\""
    ].compactMap { try? NSRegularExpression(pattern: $0) }

    private static let hyphenRegex = try? NSRegularExpression(
        pattern: "\\b[А-ЯЁA-Z][а-яёa-z]+-[А-ЯЁA-Zа-яёa-z]{2,}\\b"
    )

    private static let standardOrTechRegex = try? NSRegularExpression(
        pattern: "\\b(?:ГОСТ|ПУЭ|СНиП|СП|ISO|IEEE|RFC|DN|ВВГнг)\\s*(?:\\([А-ЯЁA-Zа-яёa-z]+\\))?\\s*[-]?[0-9A-Za-zА-Яа-я]+(?:[-./][0-9A-Za-z]+)*\\b"
    )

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

    private func loadMemoryUnlocked(for chatName: String) -> ChatMemoryRecord {
        if let cached = memoryCache[chatName] {
            return cached
        }
        guard let url = memoryFileURL(for: chatName),
              let data = try? Data(contentsOf: url),
              let record = try? JSONDecoder().decode(ChatMemoryRecord.self, from: data) else {
            let empty = ChatMemoryRecord(
                chatName: chatName,
                updatedAt: Date(),
                activeTopicEntities: [],
                rollingSummary: "",
                recentTurns: [],
                topicBoundaryTurnCount: nil,
                activeCalculationSummary: nil
            )
            memoryCache[chatName] = empty
            return empty
        }
        memoryCache[chatName] = record
        return record
    }

    func loadMemory(for chatName: String) -> ChatMemoryRecord {
        lock.lock()
        defer { lock.unlock() }
        return loadMemoryUnlocked(for: chatName)
    }

    /// Обновляет кэш в памяти мгновенно, а запись на накопитель выполняет асинхронно на фоновой очереди,
    /// чтобы не блокировать MainActor при отправке и завершении сообщений.
    private func saveMemoryUnlocked(_ record: ChatMemoryRecord) {
        memoryCache[record.chatName] = record
        let snapshot = record
        ioQueue.async { [weak self] in
            guard let url = self?.memoryFileURL(for: snapshot.chatName),
                  let data = try? JSONEncoder().encode(snapshot) else {
                return
            }
            try? data.write(to: url, options: .atomic)
        }
    }

    private func cleanForMemory(_ text: String) -> String {
        var cleaned = text

        while let thinkOpen = cleaned.range(of: "<think>"),
              let thinkClose = cleaned.range(of: "</think>"),
              thinkOpen.lowerBound < thinkClose.upperBound {
            cleaned.removeSubrange(thinkOpen.lowerBound..<thinkClose.upperBound)
        }
        if let thinkClose = cleaned.range(of: "</think>") {
            cleaned.removeSubrange(cleaned.startIndex..<thinkClose.upperBound)
        }
        if let thinkOpen = cleaned.range(of: "<think>") {
            cleaned.removeSubrange(thinkOpen.lowerBound..<cleaned.endIndex)
        }

        if let footerRange = cleaned.range(of: "\n\n*🔎") {
            cleaned = String(cleaned[..<footerRange.lowerBound])
        }

        let controlMarkers = [
            "<|im_end|>",
            "<|im_start|>",
            "<｜end▁of▁sentence｜>",
            "<｜begin▁of▁sentence｜>",
            "<|eot_id|>",
            "<end_of_turn>",
            "</s>"
        ]
        for marker in controlMarkers {
            cleaned = cleaned.replacingOccurrences(of: marker, with: "")
        }

        return cleaned
            .replacingOccurrences(of: "[ \\t]+", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "\\n{2,}", with: "\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func appendTurnToRollingSummary(record: inout ChatMemoryRecord, evictedTurn: ChatMemoryTurn) {
        let prefix = evictedTurn.role == "user" ? "В" : "О"
        let singleLine = evictedTurn.text.replacingOccurrences(of: "\n", with: " ")
        let snippet = DocumentClauseParser.truncateAtWordBoundary(singleLine, maxChars: 110)
        guard !snippet.isEmpty else { return }
        let entry = "\(prefix): \(snippet)"
        if record.rollingSummary.isEmpty {
            record.rollingSummary = entry
        } else {
            let combined = "\(record.rollingSummary) | \(entry)"
            if combined.count > 650 {
                let startIdx = combined.index(combined.endIndex, offsetBy: -650)
                if let pipeIdx = combined[startIdx...].firstIndex(of: "|") {
                    record.rollingSummary = String(combined[combined.index(after: pipeIdx)...]).trimmingCharacters(in: .whitespaces)
                } else {
                    record.rollingSummary = String(combined[startIdx...])
                }
            } else {
                record.rollingSummary = combined
            }
        }
    }

    private func evictOverflowTurnsIfNeeded(record: inout ChatMemoryRecord) {
        while record.recentTurns.count > maxRecentTurns {
            let evicted = record.recentTurns.removeFirst()
            appendTurnToRollingSummary(record: &record, evictedTurn: evicted)
            if let boundary = record.topicBoundaryTurnCount {
                record.topicBoundaryTurnCount = max(0, boundary - 1)
            }
        }
    }

    private func isRefusalOrMissingInfoResponse(_ lowerText: String) -> Bool {
        let refusalMarkers = [
            "не упоминается в источниках",
            "нет информации в источниках",
            "в тексте нет",
            "в документе нет",
            "в предоставленном контексте нет",
            "не указано в документе",
            "информация отсутствует",
            "not mentioned in the",
            "no information in the",
            "not provided in the context"
        ]
        return refusalMarkers.contains { lowerText.contains($0) }
    }

    func syncFromMessagesIfNeeded(chatName: String, messages: [Message]) {
        guard !chatName.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }

        var record = loadMemoryUnlocked(for: chatName)
        if !record.recentTurns.isEmpty || messages.isEmpty { return }

        let valid = messages.filter {
            ($0.sender == .user || $0.sender == .system)
            && $0.state != .error
            && !cleanForMemory($0.text).isEmpty
        }

        for msg in valid.suffix(maxRecentTurns) {
            let role = (msg.sender == .user) ? "user" : "assistant"
            let clean = String(cleanForMemory(msg.text).prefix(650))
            guard !clean.isEmpty else { continue }
            record.recentTurns.append(ChatMemoryTurn(id: msg.id, role: role, text: clean, timestamp: Date()))
            if role == "user" || !isRefusalOrMissingInfoResponse(clean.lowercased()) {
                let entities = extractNamedEntities(from: clean)
                if !entities.isEmpty {
                    record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: entities)
                }
            }
        }
        record.updatedAt = Date()
        saveMemoryUnlocked(record)
    }

    func recordUserTurn(chatName: String, text: String) {
        let cleaned = cleanForMemory(text)
        guard !chatName.isEmpty, !cleaned.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }

        var record = loadMemoryUnlocked(for: chatName)
        let compact = String(cleaned.prefix(650))

        if record.recentTurns.last?.role == "user" && record.recentTurns.last?.text == compact {
            return
        }

        record.recentTurns.append(ChatMemoryTurn(id: UUID(), role: "user", text: compact, timestamp: Date()))
        evictOverflowTurnsIfNeeded(record: &record)

        let extracted = extractNamedEntities(from: compact)
        if !extracted.isEmpty {
            record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: extracted)
        }
        record.updatedAt = Date()
        saveMemoryUnlocked(record)
    }

    func recordAssistantTurn(chatName: String, text: String) {
        let cleaned = cleanForMemory(text)
        guard !chatName.isEmpty, !cleaned.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }

        var record = loadMemoryUnlocked(for: chatName)
        let compact = String(cleaned.prefix(750))

        if record.recentTurns.last?.role == "assistant" && record.recentTurns.last?.text == compact {
            return
        }

        record.recentTurns.append(ChatMemoryTurn(id: UUID(), role: "assistant", text: compact, timestamp: Date()))
        evictOverflowTurnsIfNeeded(record: &record)

        if !isRefusalOrMissingInfoResponse(compact.lowercased()) {
            let extracted = extractNamedEntities(from: compact)
            if !extracted.isEmpty {
                record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: extracted)
            }
        }
        record.updatedAt = Date()
        saveMemoryUnlocked(record)
    }

    func recordCalculationSummary(chatName: String, summary: String) {
        let trimmed = summary.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !chatName.isEmpty, !trimmed.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }

        var record = loadMemoryUnlocked(for: chatName)
        record.activeCalculationSummary = String(trimmed.prefix(320))
        record.updatedAt = Date()
        saveMemoryUnlocked(record)
    }

    func notifyTopicShift(for chatName: String) {
        guard !chatName.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }

        var record = loadMemoryUnlocked(for: chatName)
        let newBoundary: Int
        if record.recentTurns.last?.role == "user" {
            newBoundary = max(0, record.recentTurns.count - 1)
        } else {
            newBoundary = record.recentTurns.count
        }

        record.topicBoundaryTurnCount = newBoundary
        record.activeTopicEntities.removeAll()
        record.rollingSummary = ""
        record.activeCalculationSummary = nil

        if newBoundary < record.recentTurns.count {
            for turn in record.recentTurns[newBoundary...] {
                let entities = extractNamedEntities(from: turn.text)
                if !entities.isEmpty {
                    record.activeTopicEntities = mergeEntities(existing: record.activeTopicEntities, newEntities: entities)
                }
            }
        }

        record.updatedAt = Date()
        saveMemoryUnlocked(record)
    }

    func clearMemory(for chatName: String) {
        lock.lock()
        memoryCache.removeValue(forKey: chatName)
        lock.unlock()

        ioQueue.async { [weak self] in
            guard let url = self?.memoryFileURL(for: chatName) else { return }
            try? FileManager.default.removeItem(at: url)
        }
    }

    func deleteMemory(for chatName: String) {
        clearMemory(for: chatName)
    }

    func renameMemory(from oldName: String, to newName: String) {
        let cleanOld = oldName.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanNew = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanOld.isEmpty, !cleanNew.isEmpty, cleanOld != cleanNew else { return }

        lock.lock()
        var record = loadMemoryUnlocked(for: cleanOld)
        memoryCache.removeValue(forKey: cleanOld)
        record.chatName = cleanNew
        record.updatedAt = Date()
        memoryCache[cleanNew] = record
        let snapshot = record
        lock.unlock()

        ioQueue.async { [weak self] in
            if let oldURL = self?.memoryFileURL(for: cleanOld) {
                try? FileManager.default.removeItem(at: oldURL)
            }
            if let newURL = self?.memoryFileURL(for: cleanNew),
               let data = try? JSONEncoder().encode(snapshot) {
                try? data.write(to: newURL, options: .atomic)
            }
        }
    }

    func activeTopicHint(for chatName: String, excluding currentQuery: String) -> String {
        let record = loadMemory(for: chatName)
        let currentLower = currentQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        let boundary = min(max(0, record.topicBoundaryTurnCount ?? 0), record.recentTurns.count)
        var turns = Array(record.recentTurns[boundary...])

        while let last = turns.last, last.role == "user" {
            turns.removeLast()
        }

        if let lastAssistant = turns.last(where: { $0.role == "assistant" }) {
            let cleanAssistant = cleanForMemory(lastAssistant.text)
            let recentEntities = extractNamedEntities(from: cleanAssistant)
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

    func buildColdStartDialogueBlock(
        for chatName: String,
        excluding currentQuery: String,
        skipLatestExchange: Bool = false,
        maxChars: Int = 1500
    ) -> String {
        let record = loadMemory(for: chatName)
        let boundary = min(max(0, record.topicBoundaryTurnCount ?? 0), record.recentTurns.count)
        var turns = Array(record.recentTurns[boundary...])
        let normalizedQuery = cleanForMemory(stripFollowUpSuffix(from: currentQuery)).lowercased()

        while let last = turns.last, last.role == "user" {
            turns.removeLast()
        }
        if let last = turns.last,
           cleanForMemory(last.text).lowercased() == normalizedQuery {
            turns.removeLast()
        }

        var alternatingTurns: [ChatMemoryTurn] = []
        for turn in turns {
            let sanitizedText = cleanForMemory(turn.text)
            guard !sanitizedText.isEmpty else { continue }
            let sanitizedTurn = ChatMemoryTurn(id: turn.id, role: turn.role, text: sanitizedText, timestamp: turn.timestamp)
            if let prev = alternatingTurns.last, prev.role == sanitizedTurn.role {
                alternatingTurns[alternatingTurns.count - 1] = sanitizedTurn
            } else {
                alternatingTurns.append(sanitizedTurn)
            }
        }

        if skipLatestExchange {
            if alternatingTurns.last?.role == "assistant" {
                alternatingTurns.removeLast()
            }
            if alternatingTurns.last?.role == "user" {
                alternatingTurns.removeLast()
            }
        }

        let recent = Array(alternatingTurns.suffix(6))
        let hasValidSummary = (boundary == 0) && !record.rollingSummary.isEmpty
        let hasCalcSummary = !(record.activeCalculationSummary?.isEmpty ?? true)
        guard !recent.isEmpty || hasValidSummary || hasCalcSummary else { return "" }

        var parts: [String] = []
        var currentLength = 0

        if hasValidSummary {
            let cleanSummary = cleanForMemory(record.rollingSummary)
            if !cleanSummary.isEmpty {
                let summaryLine = "Краткая память ранних ходов: \(DocumentClauseParser.truncateAtWordBoundary(cleanSummary, maxChars: max(180, maxChars / 3)))"
                if summaryLine.count < maxChars {
                    parts.append(summaryLine)
                    currentLength += summaryLine.count + 2
                }
            }
        }

        if let calcSummary = record.activeCalculationSummary, !calcSummary.isEmpty {
            let calcLine = "Ключевые расчёты текущей темы: \(calcSummary)"
            if currentLength + calcLine.count < maxChars {
                parts.append(calcLine)
                currentLength += calcLine.count + 2
            }
        }

        if !recent.isEmpty {
            let header = "Предыдущие сообщения этого диалога:"
            var selectedLines: [String] = []
            currentLength += header.count + 1

            for turn in recent.reversed() {
                let label = (turn.role == "user") ? "Пользователь" : "Ассистент"
                let line = "\(label): \(String(turn.text.prefix(420)))"
                let addedLength = line.count + 1
                if currentLength + addedLength > maxChars {
                    break
                }
                selectedLines.insert(line, at: 0)
                currentLength += addedLength
            }

            if !selectedLines.isEmpty {
                parts.append(header + "\n" + selectedLines.joined(separator: "\n"))
            }
        }

        return parts.joined(separator: "\n\n")
    }

    private func stripFollowUpSuffix(from text: String) -> String {
        guard text.hasSuffix(")"),
              let openParen = text.range(of: " (", options: .backwards) else {
            return text
        }
        return String(text[..<openParen.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Выделение именованных сущностей через Apple NaturalLanguage

    private func extractNamedEntities(from text: String) -> [String] {
        var entities: [String] = []

        let nsText = text as NSString
        let fullRange = NSRange(location: 0, length: nsText.length)
        for regex in Self.quoteRegexes {
            let matches = regex.matches(in: text, range: fullRange)
            for match in matches.prefix(2) where match.numberOfRanges > 1 {
                let val = nsText.substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespacesAndNewlines)
                if val.count >= 3 && !entities.contains(where: { $0.lowercased() == val.lowercased() }) {
                    entities.append(val)
                }
            }
        }

        if let stdRegex = Self.standardOrTechRegex {
            let matches = stdRegex.matches(in: text, range: fullRange)
            for match in matches.prefix(2) {
                let val = nsText.substring(with: match.range).trimmingCharacters(in: .whitespacesAndNewlines)
                if !entities.contains(where: { $0.lowercased() == val.lowercased() }) {
                    entities.append(val)
                }
            }
        }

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

        if let hyphenRegex = Self.hyphenRegex {
            let matches = hyphenRegex.matches(in: text, range: fullRange)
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
