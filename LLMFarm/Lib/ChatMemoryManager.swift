//
//  ChatMemoryManager.swift
//  LLMFarm
//

import Foundation

final class ChatMemoryManager {
    static let shared = ChatMemoryManager()

    private struct ChatTopicState {
        var activeSubject: String = ""
        var secondarySubject: String = ""
        var lastSearchQuery: String = ""
        var recentEntities: [String] = []
        var updatedAt: Date = Date()
    }

    private var states: [String: ChatTopicState] = [:]
    private let lock = NSLock()

    private init() {}

    // MARK: - Очистка текста от служебных хвостов и источников

    func stripArtifacts(from text: String) -> String {
        var cleaned = text

        // Удаляем блок рассуждений <think>...</think> (включая незакрытый при обрыве)
        cleaned = cleaned.replacingOccurrences(
            of: #"<think>[\s\S]*?</think>"#,
            with: "",
            options: [.regularExpression, .caseInsensitive]
        )
        if let openThinkRange = cleaned.range(of: "<think>", options: .caseInsensitive) {
            cleaned = String(cleaned[..<openThinkRange.lowerBound])
        }

        // Удаляем футер веб-источников, чтобы не засорять контекст следующих ходов
        if let footerRange = cleaned.range(of: "

*🔎") {
            cleaned = String(cleaned[..<footerRange.lowerBound])
        } else if let footerRangeAlt = cleaned.range(of: "*🔎") {
            cleaned = String(cleaned[..<footerRangeAlt.lowerBound])
        }

        // Удаляем служебные стоп-токены моделей
        let stopTokens = [
            "<|im_end|>", "<|im_start|>", "<|eot_id|>", "<|end|>",
            "<end_of_turn>", "<start_of_turn>", "</s>", "<|endoftext|>"
        ]
        for token in stopTokens {
            cleaned = cleaned.replacingOccurrences(of: token, with: "")
        }

        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Гидратация и обновление памяти диалога

    func hydrateFromHistory(chatId: String, messages: [Message]) {
        let key = normalizedChatKey(chatId)
        lock.lock()
        states[key] = ChatTopicState()
        lock.unlock()

        for msg in messages {
            let clean = stripArtifacts(from: msg.text)
            guard !clean.isEmpty else { continue }
            if msg.sender == .user || msg.sender == .user_rag {
                recordTurn(chatId: key, userMessage: clean, assistantMessage: nil)
            } else {
                recordAssistantOnly(chatId: key, assistantMessage: clean)
            }
        }
    }

    func recordUserTurn(chatName: String, text: String) {
        recordTurn(chatId: chatName, userMessage: text, assistantMessage: nil)
    }

    func recordTurn(chatId: String, userMessage: String, assistantMessage: String? = nil) {
        let key = normalizedChatKey(chatId)
        let cleanedUser = normalizeSpaces(stripArtifacts(from: userMessage))
        guard !cleanedUser.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }

        var state = states[key] ?? ChatTopicState()
        let extracted = extractKeyTerms(from: cleanedUser)
        let namedEntities = extractNamedOrTechnicalEntities(from: cleanedUser)

        // Если это сравнение двух сущностей ("сравни A и B" или "A vs B")
        if let pair = extractComparisonSubjects(from: cleanedUser) {
            if !pair.first.isEmpty {
                if !state.activeSubject.isEmpty && pair.second.isEmpty {
                    state.secondarySubject = pair.first
                } else {
                    state.activeSubject = pair.first
                    if !pair.second.isEmpty {
                        state.secondarySubject = pair.second
                    }
                }
            }
        } else if !isFollowUpQuery(cleanedUser, hasActiveSubject: !state.activeSubject.isEmpty), !extracted.isEmpty {
            let newSubject = !namedEntities.isEmpty
                ? namedEntities.prefix(4).joined(separator: " ")
                : extracted.prefix(5).joined(separator: " ")
            if !state.activeSubject.isEmpty && state.activeSubject.lowercased() != newSubject.lowercased() {
                state.secondarySubject = state.activeSubject
            }
            state.activeSubject = newSubject
        }

        let priorityTerms = namedEntities + extracted
        if !priorityTerms.isEmpty {
            var merged = priorityTerms + state.recentEntities
            var seen = Set<String>()
            merged = merged.filter { seen.insert($0.lowercased()).inserted }
            state.recentEntities = Array(merged.prefix(14))
        }

        if let assistant = assistantMessage {
            let cleanAssistant = normalizeSpaces(stripArtifacts(from: assistant))
            if !cleanAssistant.isEmpty {
                let assistantEntities = extractNamedOrTechnicalEntities(from: cleanAssistant).prefix(4)
                if !assistantEntities.isEmpty {
                    var merged = state.recentEntities + assistantEntities
                    var seen = Set<String>()
                    merged = merged.filter { seen.insert($0.lowercased()).inserted }
                    state.recentEntities = Array(merged.prefix(14))
                }
            }
        }

        state.updatedAt = Date()
        states[key] = state
    }

    private func recordAssistantOnly(chatId: String, assistantMessage: String) {
        let cleaned = normalizeSpaces(stripArtifacts(from: assistantMessage))
        guard !cleaned.isEmpty else { return }

        lock.lock()
        defer { lock.unlock() }

        var state = states[chatId] ?? ChatTopicState()
        let entities = extractNamedOrTechnicalEntities(from: cleaned).prefix(4)
        if !entities.isEmpty {
            var merged = state.recentEntities + entities
            var seen = Set<String>()
            merged = merged.filter { seen.insert($0.lowercased()).inserted }
            state.recentEntities = Array(merged.prefix(14))
        }
        if state.activeSubject.isEmpty, !entities.isEmpty {
            state.activeSubject = entities.prefix(3).joined(separator: " ")
        }
        state.updatedAt = Date()
        states[chatId] = state
    }

    func recordResolvedSearch(chatId: String, resolvedQuery: String) {
        let key = normalizedChatKey(chatId)
        lock.lock()
        defer { lock.unlock() }
        var state = states[key] ?? ChatTopicState()
        state.lastSearchQuery = resolvedQuery
        state.updatedAt = Date()
        states[key] = state
    }

    func clearMemory(for chatId: String) {
        let key = normalizedChatKey(chatId)
        lock.lock()
        defer { lock.unlock() }
        states.removeValue(forKey: key)
    }

    func currentTopicAnchor(for chatId: String) -> String {
        let key = normalizedChatKey(chatId)
        lock.lock()
        defer { lock.unlock() }
        guard let state = states[key] else { return "" }
        if !state.activeSubject.isEmpty && !state.secondarySubject.isEmpty {
            return "\(state.activeSubject) (в контексте также: \(state.secondarySubject))"
        }
        return state.activeSubject
    }

    // MARK: - Построение контекстного поискового запроса

    func buildContextualSearchQuery(
        for rawQuery: String,
        messages: [Message],
        chatId: String?
    ) -> String {
        let trimmed = normalizeSpaces(stripArtifacts(from: rawQuery))
        guard !trimmed.isEmpty else { return rawQuery }

        let key = normalizedChatKey(chatId ?? "default")
        syncStateIfNeeded(chatKey: key, messages: messages)

        lock.lock()
        let state = states[key]
        lock.unlock()

        let hasSubject = !(state?.activeSubject.isEmpty ?? true)
        guard isFollowUpQuery(trimmed, hasActiveSubject: hasSubject) else {
            let direct = stripSearchFluff(trimmed)
            recordResolvedSearch(chatId: key, resolvedQuery: direct)
            return direct
        }

        // Если пользователь спрашивает про "второй / второго / второй вариант"
        let lower = trimmed.lowercased()
        let asksSecond = ["второй", "второго", "вторая", "вторую", "втором", "second", "latter"]
            .contains { lower.contains($0) }

        let anchorTopic: String
        if asksSecond, let second = state?.secondarySubject, !second.isEmpty {
            anchorTopic = second
        } else {
            anchorTopic = resolveAnchorTopic(from: messages, fallbackState: state)
        }

        guard !anchorTopic.isEmpty else {
            return stripSearchFluff(trimmed)
        }

        let coreFollowUp = stripSearchFluff(trimmed)
        if coreFollowUp.lowercased().contains(anchorTopic.lowercased()) {
            return coreFollowUp
        }

        let combined = "\(anchorTopic) \(coreFollowUp)"
            .replacingOccurrences(of: "\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        recordResolvedSearch(chatId: key, resolvedQuery: combined)
        return combined
    }

    // MARK: - Сборка компактного контекста диалога для LLM

    func buildDialogueContextForPrompt(
        messages: [Message],
        chatId: String,
        maxTurns: Int = 6,
        maxTotalChars: Int = 1800,
        includeTurnHistory: Bool = true
    ) -> String {
        let key = normalizedChatKey(chatId)
        syncStateIfNeeded(chatKey: key, messages: messages)

        var sections: [String] = []
        let topic = currentTopicAnchor(for: key)
        if !topic.isEmpty {
            sections.append("Current conversation topic: \(topic)")
        }

        if includeTurnHistory {
            let valid = messages.compactMap { msg -> (String, String)? in
                let clean = normalizeSpaces(stripArtifacts(from: msg.text))
                guard !clean.isEmpty else { return nil }
                let role = (msg.sender == .user || msg.sender == .user_rag) ? "User" : "Assistant"
                return (role, clean)
            }

            // Исключаем текущее (последнее) сообщение пользователя, так как оно пойдёт в USER QUESTION
            let historySlice = valid.dropLast().suffix(maxTurns)
            if !historySlice.isEmpty {
                var turnLines: [String] = []
                var usedChars = 0
                let perMsgCap = max(180, maxTotalChars / max(1, historySlice.count))

                for (role, content) in historySlice.reversed() {
                    let snippet = trimAtSentence(content, maxChars: perMsgCap)
                    let line = "\(role): \(snippet)"
                    if usedChars + line.count > maxTotalChars && !turnLines.isEmpty {
                        break
                    }
                    turnLines.append(line)
                    usedChars += line.count + 1
                }

                if !turnLines.isEmpty {
                    sections.append("Recent conversation history:")
                    sections.append(contentsOf: turnLines.reversed())
                }
            }
        }

        guard !sections.isEmpty else { return "" }
        return "[CONVERSATION CONTEXT]
" + sections.joined(separator: "
")
    }

    func buildCompactDialogueContext(messages: [Message], maxTurns: Int = 4) -> String {
        buildDialogueContextForPrompt(
            messages: messages,
            chatId: "default",
            maxTurns: maxTurns,
            maxTotalChars: 1200,
            includeTurnHistory: true
        )
    }

    // MARK: - Внутренние хелперы

    private func normalizedChatKey(_ raw: String) -> String {
        let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? "default" : t
    }

    private func syncStateIfNeeded(chatKey: String, messages: [Message]) {
        lock.lock()
        let exists = states[chatKey] != nil
        lock.unlock()

        if !exists, !messages.isEmpty {
            hydrateFromHistory(chatId: chatKey, messages: messages)
        }
    }

    private func resolveAnchorTopic(from messages: [Message], fallbackState: ChatTopicState?) -> String {
        if let topic = fallbackState?.activeSubject, !topic.isEmpty {
            return topic
        }

        let previousUserMessages = messages
            .filter { $0.sender == .user || $0.sender == .user_rag }
            .dropLast()
            .reversed()

        for msg in previousUserMessages {
            let cleaned = normalizeSpaces(stripArtifacts(from: msg.text))
            if !cleaned.isEmpty && !isFollowUpQuery(cleaned, hasActiveSubject: false) {
                let entities = extractNamedOrTechnicalEntities(from: cleaned)
                if !entities.isEmpty {
                    return entities.prefix(4).joined(separator: " ")
                }
                let terms = extractKeyTerms(from: cleaned)
                if !terms.isEmpty {
                    return terms.prefix(5).joined(separator: " ")
                }
            }
        }

        if let entities = fallbackState?.recentEntities, !entities.isEmpty {
            return entities.prefix(4).joined(separator: " ")
        }
        return ""
    }

    private func isFollowUpQuery(_ text: String, hasActiveSubject: Bool) -> Bool {
        let lower = text.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
        let words = lower.components(separatedBy: CharacterSet.alphanumerics.inverted).filter { !$0.isEmpty }
        guard !words.isEmpty else { return false }

        // Если в вопросе уже явно названы два объекта сравнения ("A vs B" или "сравни A и B"), это самостоятельный запрос
        let entities = extractNamedOrTechnicalEntities(from: text)
        if entities.count >= 2 && (lower.contains(" vs ") || lower.contains("против") || lower.contains(" или ")) {
            return false
        }

        let anaphoricTokens: Set<String> = [
            "он", "она", "оно", "они", "его", "ее", "её", "их", "ему", "ей", "им",
            "это", "эта", "этот", "эти", "этого", "этой", "этих", "нем", "нём", "ней", "них",
            "там", "туда", "оттуда", "здесь", "сюда", "такой", "такая", "такие",
            "первый", "первого", "второй", "второго", "последний", "последнего",
            "it", "its", "they", "them", "their", "this", "that", "these", "those",
            "he", "she", "him", "her", "there", "same", "former", "latter"
        ]
        if !anaphoricTokens.isDisjoint(with: Set(words)) {
            return true
        }

        let followUpPrefixes = [
            "а ", "и ", "но ", "ну ", "а что", "что насчет", "что насчёт",
            "подробнее", "расскажи подробнее", "а сколько", "а какая", "а какой",
            "а какие", "а где", "а когда", "а почему", "а зачем", "чем отличается",
            "какие плюсы", "какие минусы", "плюсы и минусы", "характеристики",
            "what about", "how about", "and ", "but ", "tell me more", "more about",
            "how much", "when did", "where is", "why is", "pros and cons"
        ]
        for prefix in followUpPrefixes {
            if lower.hasPrefix(prefix) {
                return true
            }
        }

        if words.count <= 3 {
            return true
        }

        // Если тема уже активна, а в новом вопросе 4-6 слов и нет ни одного имени собственного/модели/числа
        if hasActiveSubject && words.count <= 6 && entities.isEmpty {
            return true
        }

        return false
    }

    private func extractComparisonSubjects(from text: String) -> (first: String, second: String)? {
        let lower = text.lowercased()
        guard lower.hasPrefix("сравни") || lower.contains(" vs ") || lower.contains("сравнении с") else {
            return nil
        }

        let cleaned = text
            .replacingOccurrences(of: #"(?i)^сравни(ть)?\s+"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: #"(?i)\s+в\s+сравнении\s+с\s+"#, with: " vs ", options: .regularExpression)
            .replacingOccurrences(of: #"(?i)\s+с\s+"#, with: " vs ", options: .regularExpression)
            .replacingOccurrences(of: #"(?i)\s+и\s+"#, with: " vs ", options: .regularExpression)

        let parts = cleaned.components(separatedBy: " vs ")
            .map { extractKeyTerms(from: $0).prefix(4).joined(separator: " ") }
            .filter { !$0.isEmpty }

        if parts.count >= 2 {
            return (parts[0], parts[1])
        } else if parts.count == 1 {
            return (parts[0], "")
        }
        return nil
    }

    private func extractNamedOrTechnicalEntities(from text: String) -> [String] {
        let tokens = text
            .components(separatedBy: CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-._+")).inverted)
            .filter { $0.count >= 2 }

        var entities: [String] = []
        var seen = Set<String>()

        for (idx, token) in tokens.enumerated() {
            let lower = token.lowercased()
            guard !seen.contains(lower) else { continue }

            let hasDigits = token.rangeOfCharacter(from: .decimalDigits) != nil
            let isAcronym = token.count >= 2 && token == token.uppercased() && token.rangeOfCharacter(from: .letters) != nil
            let isMidSentenceCapitalized = idx > 0 && token.first?.isUppercase == true

            if hasDigits || isAcronym || isMidSentenceCapitalized {
                seen.insert(lower)
                entities.append(token)
            }
        }
        return entities
    }

    private func extractKeyTerms(from text: String) -> [String] {
        let stopWords: Set<String> = [
            "как", "что", "где", "когда", "почему", "зачем", "какой", "какая", "какие",
            "сколько", "кто", "чем", "чего", "кому", "кем", "про", "для", "без", "под",
            "над", "при", "после", "перед", "через", "между", "или", "либо", "если",
            "чтобы", "также", "тоже", "очень", "просто", "можно", "нужно", "надо",
            "скажи", "расскажи", "объясни", "найди", "поищи", "покажи", "дай", "напиши",
            "пожалуйста", "привет", "здравствуй", "подскажи", "стоит", "ли", "бы", "же",
            "в", "на", "с", "со", "к", "ко", "по", "о", "об", "от", "до", "из", "у", "за", "не", "ни", "и", "а", "но",
            "the", "a", "an", "in", "on", "at", "to", "for", "of", "with", "by", "from",
            "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
            "do", "does", "did", "will", "would", "can", "could", "should", "may", "might",
            "what", "where", "when", "why", "how", "which", "who", "whom", "whose",
            "tell", "me", "about", "find", "search", "show", "give", "explain", "please", "and", "or", "but"
        ]

        let rawTokens = text
            .components(separatedBy: CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-._+")).inverted)
            .filter { $0.count >= 2 }

        var result: [String] = []
        var seen = Set<String>()
        for token in rawTokens {
            let lower = token.lowercased()
            if !stopWords.contains(lower), seen.insert(lower).inserted {
                result.append(token)
            }
        }
        return result
    }

    private func stripSearchFluff(_ text: String) -> String {
        let patterns = [
            #"(?i)^(а\s+)?(скажи|расскажи|подскажи|объясни|найди|поищи|покажи)(\s+пожалуйста)?(\s+мне)?(\s+про|\s+о|\s+об)?\s+"#,
            #"(?i)^(please\s+)?(tell\s+me|explain|find|search\s+for|show\s+me)(\s+about)?\s+"#
        ]
        var res = text
        for p in patterns {
            res = res.replacingOccurrences(of: p, with: "", options: .regularExpression)
        }
        return res.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func trimAtSentence(_ text: String, maxChars: Int) -> String {
        guard text.count > maxChars else { return text }
        let slice = String(text.prefix(maxChars))
        if let idx = slice.lastIndex(where: { $0 == "." || $0 == "!" || $0 == "?" || $0 == ";" }),
           slice.distance(from: slice.startIndex, to: idx) > maxChars / 2 {
            return String(slice[...idx])
        }
        return slice + "…"
    }

    private func normalizeSpaces(_ text: String) -> String {
        text
            .replacingOccurrences(of: "\s+", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
