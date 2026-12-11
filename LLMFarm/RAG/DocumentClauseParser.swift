//
//  DocumentClauseParser.swift
//  LLMFarm
//
//  Точный структурный парсер глав, разделов и нумерованных пунктов (X.Y.) документов
//  с сохранением вложенных подпунктов (1), 2)...) внутри родительского пункта
//  и безопасной нарезкой строго по границам предложений и слов.
//

import Foundation
import NaturalLanguage

public struct ParsedDocumentClause: Identifiable, Codable, Equatable {
    public let id: UUID
    public let chapter: String?          // Например: "Глава 4. Страховой случай" или "Приложение 2"
    public let clauseNumber: String?     // Например: "4.2" или "1.15"
    public let title: String             // Краткий заголовок / начало пункта
    public let content: String           // Полный текст пункта вместе с подпунктами 1), 2)...
    public let pageNumber: Int
    public let subItems: [String]        // Вложенные пункты вида "1) ...", "2) ..."

    public var fullPath: String {
        var parts: [String] = []
        if let chapter, !chapter.isEmpty { parts.append(chapter) }
        if let clauseNumber, !clauseNumber.isEmpty { parts.append("п. \(clauseNumber)") }
        parts.append("Стр. \(pageNumber)")
        return parts.joined(separator: " • ")
    }

    public init(
        chapter: String?,
        clauseNumber: String?,
        title: String,
        content: String,
        pageNumber: Int,
        subItems: [String] = []
    ) {
        self.id = UUID()
        self.chapter = chapter
        self.clauseNumber = clauseNumber
        self.title = title
        self.content = content
        self.pageNumber = pageNumber
        self.subItems = subItems
    }
}

public enum DocumentClauseParser {

    // Заголовки глав, разделов, статей, приложений (RU + KZ + EN)
    private static let structuralHeaderRegex = try! NSRegularExpression(
        pattern: #"(?im)(?:^|(?<=\s|\n))((?:Глава|Раздел|Статья|Приложение|Бөлім|Тарау|Қосымша|Chapter|Section|Appendix)\s+[0-9№IVX]+[^\n.;]{0,90})"#,
        options: []
    )

    // Настоящие пункты вида "1.1.", "3.2.", "4.2.", "5.1.", "1.15."
    // Исключает даты (18.09.2026), коды с тремя сегментами (E99.293.012) и десятичные числа
    private static let clauseMarkerRegex = try! NSRegularExpression(
        pattern: #"(?:^|(?<=\s|\n))(\d{1,2}\.\d{1,2})\.(?!\d)(?=\s+[А-ЯЁA-ZӘІҢҒҮҰҚӨҺ«\"\(])"#,
        options: []
    )

    // Вложенные подпункты вида "1) ...", "2) ..." внутри пункта
    private static let subItemRegex = try! NSRegularExpression(
        pattern: #"(?:^|(?<=\s|;|:))(\d{1,2}\))\s+([^;]+?)(?=(?:\s+\d{1,2}\)\s+)|$)"#,
        options: []
    )

    /// Разбирает страницы документа на точные пункты/разделы без разрыва слов и чисел
    public static func parseClauses(from pages: [(pageNumber: Int, text: String)]) -> [ParsedDocumentClause] {
        var result: [ParsedDocumentClause] = []
        var activeChapter: String? = nil

        for page in pages {
            let normalizedText = normalizeWhitespace(page.text)
            guard !normalizedText.isEmpty else { continue }

            let nsText = normalizedText as NSString
            let fullRange = NSRange(location: 0, length: nsText.length)

            // Обновляем текущую главу/раздел, если они встречаются на странице
            let headerMatches = structuralHeaderRegex.matches(in: normalizedText, range: fullRange)
            var chapterRanges: [(range: NSRange, title: String)] = []
            for match in headerMatches {
                let title = cleanHeaderTitle(nsText.substring(with: match.range(at: 1)))
                if !title.isEmpty {
                    chapterRanges.append((match.range(at: 1), title))
                    activeChapter = title
                }
            }

            // Находим границы всех реальных пунктов X.Y. на странице
            let clauseMatches = clauseMarkerRegex.matches(in: normalizedText, range: fullRange)

            if clauseMatches.isEmpty {
                let fallbackClauses = splitBySentenceBoundaries(
                    text: normalizedText,
                    pageNumber: page.pageNumber,
                    chapter: activeChapter
                )
                result.append(contentsOf: fallbackClauses)
                continue
            }

            // Текст до первого пункта X.Y. на странице (например, преамбула или заголовок главы)
            let firstClauseStart = clauseMatches[0].range.location
            if firstClauseStart > 20 {
                let introText = nsText.substring(with: NSRange(location: 0, length: firstClauseStart))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if introText.count >= 25 {
                    let introParts = splitBySentenceBoundaries(
                        text: introText,
                        pageNumber: page.pageNumber,
                        chapter: activeChapter
                    )
                    result.append(contentsOf: introParts)
                }
            }

            // Извлекаем каждый пункт X.Y. строго от его номера до начала следующего пункта X.Y.
            for (idx, match) in clauseMatches.enumerated() {
                let numberRange = match.range(at: 1)
                let clauseNum = nsText.substring(with: numberRange)

                let startLoc = match.range.location
                let endLoc: Int
                if idx + 1 < clauseMatches.count {
                    endLoc = clauseMatches[idx + 1].range.location
                } else {
                    endLoc = nsText.length
                }

                guard endLoc > startLoc else { continue }
                let rawClause = nsText.substring(with: NSRange(location: startLoc, length: endLoc - startLoc))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard !rawClause.isEmpty else { continue }

                let currentChapterForClause = chapterRanges.last(where: { $0.range.location <= startLoc })?.title ?? activeChapter
                let subItems = extractSubItems(from: rawClause)
                let title = makeClauseTitle(from: rawClause, clauseNumber: clauseNum)

                result.append(ParsedDocumentClause(
                    chapter: currentChapterForClause,
                    clauseNumber: clauseNum,
                    title: title,
                    content: rawClause,
                    pageNumber: page.pageNumber,
                    subItems: subItems
                ))
            }
        }

        return result
    }

    // MARK: - Вспомогательные методы

    private static func normalizeWhitespace(_ text: String) -> String {
        let collapsedSpaces = text.replacingOccurrences(
            of: #"[ \t\x0B\f\r]+"#,
            with: " ",
            options: .regularExpression
        )
        return collapsedSpaces
            .replacingOccurrences(of: #"\s*\n\s*"#, with: "\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func cleanHeaderTitle(_ raw: String) -> String {
        raw.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: " \t\n.,;:-"))
    }

    private static func makeClauseTitle(from clauseText: String, clauseNumber: String) -> String {
        let withoutNumber = clauseText
            .replacingOccurrences(of: #"^\s*\d{1,2}\.\d{1,2}\.\s*"#, with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if let sentenceEnd = withoutNumber.firstIndex(where: { ".!?;\n".contains($0) }) {
            let firstSentence = String(withoutNumber[..<sentenceEnd]).trimmingCharacters(in: .whitespaces)
            if firstSentence.count >= 8 {
                return truncateAtWordBoundary(firstSentence, maxChars: 90)
            }
        }
        return truncateAtWordBoundary(withoutNumber, maxChars: 85)
    }

    private static func extractSubItems(from clauseText: String) -> [String] {
        let ns = clauseText as NSString
        let matches = subItemRegex.matches(in: clauseText, range: NSRange(location: 0, length: ns.length))
        return matches.compactMap { match in
            guard match.numberOfRanges >= 3 else { return nil }
            let marker = ns.substring(with: match.range(at: 1))
            let body = ns.substring(with: match.range(at: 2)).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !body.isEmpty else { return nil }
            return "\(marker) \(body)"
        }
    }

    /// Безопасная разбивка по границам предложений/строк без разрыва слов и чисел
    private static func splitBySentenceBoundaries(
        text: String,
        pageNumber: Int,
        chapter: String?
    ) -> [ParsedDocumentClause] {
        let tokenizer = NLTokenizer(unit: .sentence)
        tokenizer.string = text

        var sentences: [String] = []
        tokenizer.enumerateTokens(in: text.startIndex..<text.endIndex) { range, _ in
            let piece = text[range].trimmingCharacters(in: .whitespacesAndNewlines)
            if !piece.isEmpty {
                sentences.append(piece)
            }
            return true
        }

        if sentences.isEmpty {
            let safeSnippet = truncateAtWordBoundary(text, maxChars: 650)
            return [ParsedDocumentClause(
                chapter: chapter,
                clauseNumber: nil,
                title: truncateAtWordBoundary(safeSnippet, maxChars: 75),
                content: safeSnippet,
                pageNumber: pageNumber
            )]
        }

        var chunks: [ParsedDocumentClause] = []
        var buffer: [String] = []
        var currentLen = 0

        func flush() {
            guard !buffer.isEmpty else { return }
            let joined = buffer.joined(separator: " ")
            chunks.append(ParsedDocumentClause(
                chapter: chapter,
                clauseNumber: nil,
                title: truncateAtWordBoundary(joined, maxChars: 75),
                content: joined,
                pageNumber: pageNumber
            ))
            buffer.removeAll()
            currentLen = 0
        }

        for sentence in sentences {
            if currentLen + sentence.count > 650 && !buffer.isEmpty {
                flush()
            }
            buffer.append(sentence)
            currentLen += sentence.count + 1
        }
        flush()

        return chunks
    }

    /// Обрезает строку строго по границе слова (пробелу), никогда не рвёт слово пополам
    public static func truncateAtWordBoundary(_ text: String, maxChars: Int) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count > maxChars else { return trimmed }

        let cutoffIndex = trimmed.index(trimmed.startIndex, offsetBy: maxChars)
        let prefix = String(trimmed[..<cutoffIndex])

        if let lastSpace = prefix.lastIndex(of: " ") {
            let clean = String(prefix[..<lastSpace]).trimmingCharacters(in: .whitespacesAndNewlines)
            return clean.isEmpty ? prefix : "\(clean)…"
        }
        return "\(prefix)…"
    }
}
