//
//  MessageRenderer.swift
//  LLMFarm
//

import Foundation
import SwiftUI

// MARK: - Стиль оформления ответов

enum MessageRenderStyle: String, CaseIterable {
    case docC = "DocC"
    case gitHub = "GitHub"
    case basic = "Basic"
    case none = "None"

    init(rawStyle: String) {
        self = MessageRenderStyle(rawValue: rawStyle) ?? .gitHub
    }

    var accentTint: Color {
        switch self {
        case .docC:
            return .blue
        case .gitHub:
            return .accentColor
        case .basic:
            return .secondary
        case .none:
            return .primary
        }
    }

    var codeBackground: Color {
        switch self {
        case .docC:
            return Color.blue.opacity(0.08)
        case .gitHub:
            return Color.secondary.opacity(0.14)
        case .basic:
            return Color.secondary.opacity(0.10)
        case .none:
            return Color.secondary.opacity(0.08)
        }
    }

    var mathBlockBackground: Color {
        switch self {
        case .docC:
            return Color.blue.opacity(0.07)
        case .gitHub:
            return Color.accentColor.opacity(0.08)
        case .basic:
            return Color.secondary.opacity(0.11)
        case .none:
            return Color.secondary.opacity(0.08)
        }
    }

    var mathBlockBorder: Color {
        switch self {
        case .docC:
            return Color.blue.opacity(0.25)
        case .gitHub:
            return Color.accentColor.opacity(0.25)
        case .basic:
            return Color.secondary.opacity(0.25)
        case .none:
            return Color.clear
        }
    }
}

// MARK: - Сегменты разобранного сообщения

enum MessageSegment: Identifiable, Equatable {
    case thinkingBlock(id: String, content: String, isClosed: Bool)
    case prose(id: String, text: String)
    case codeBlock(id: String, language: String?, code: String, isClosed: Bool)
    case mathBlock(id: String, latex: String, isClosed: Bool)

    var id: String {
        switch self {
        case .thinkingBlock(let id, _, _),
             .prose(let id, _),
             .codeBlock(let id, _, _, _),
             .mathBlock(let id, _, _):
            return id
        }
    }
}

// MARK: - Парсер текста на блоки (рассуждения / проза / код / блочные формулы)

enum MessageContentParser {
    static func parse(_ input: String, isStreaming: Bool) -> [MessageSegment] {
        guard !input.isEmpty else { return [] }

        var segments: [MessageSegment] = []
        var proseBuffer = ""
        var index = input.startIndex
        var segmentCounter = 0

        func flushProse() {
            let trimmed = proseBuffer.trimmingCharacters(in: .newlines)
            if !trimmed.isEmpty {
                segmentCounter += 1
                segments.append(.prose(id: "prose-\(segmentCounter)", text: trimmed))
            }
            proseBuffer = ""
        }

        while index < input.endIndex {
            // 1. Блок внутренних рассуждений <think>...</think>
            if hasCaseInsensitivePrefix(input, at: index, prefix: "<think>") {
                flushProse()
                let afterOpen = input.index(index, offsetBy: 7)
                if let closeRange = input.range(
                    of: "</think>",
                    options: [.caseInsensitive],
                    range: afterOpen..<input.endIndex
                ) {
                    let thoughtBody = String(input[afterOpen..<closeRange.lowerBound])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !thoughtBody.isEmpty {
                        segmentCounter += 1
                        segments.append(.thinkingBlock(
                            id: "think-\(segmentCounter)",
                            content: thoughtBody,
                            isClosed: true
                        ))
                    }
                    index = closeRange.upperBound
                    while index < input.endIndex && (input[index] == "\n" || input[index] == "\r") {
                        index = input.index(after: index)
                    }
                    continue
                } else {
                    let thoughtBody = String(input[afterOpen..<input.endIndex])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    segmentCounter += 1
                    segments.append(.thinkingBlock(
                        id: "think-\(segmentCounter)",
                        content: thoughtBody,
                        isClosed: !isStreaming
                    ))
                    break
                }
            }

            // 2. Блок кода ```...```
            if input[index...].hasPrefix("```") {
                flushProse()
                let afterFence = input.index(index, offsetBy: 3)

                var lang: String? = nil
                var contentStart = afterFence
                if let newlineIdx = input[afterFence...].firstIndex(of: "\n") {
                    let firstLine = String(input[afterFence..<newlineIdx])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !firstLine.isEmpty && !firstLine.contains(" ") {
                        lang = firstLine
                    }
                    contentStart = input.index(after: newlineIdx)
                } else {
                    let tail = String(input[afterFence...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !tail.isEmpty && !tail.contains(" ") && !isStreaming {
                        lang = tail
                    }
                    segmentCounter += 1
                    segments.append(.codeBlock(
                        id: "code-\(segmentCounter)",
                        language: lang,
                        code: "",
                        isClosed: false
                    ))
                    break
                }

                if let closeRange = input.range(of: "```", range: contentStart..<input.endIndex) {
                    var codeBody = String(input[contentStart..<closeRange.lowerBound])
                    if codeBody.hasSuffix("\n") {
                        codeBody.removeLast()
                    }
                    segmentCounter += 1
                    segments.append(.codeBlock(
                        id: "code-\(segmentCounter)",
                        language: lang,
                        code: codeBody,
                        isClosed: true
                    ))
                    index = closeRange.upperBound
                    if index < input.endIndex && input[index] == "\n" {
                        index = input.index(after: index)
                    }
                    continue
                } else {
                    let codeBody = String(input[contentStart..<input.endIndex])
                    segmentCounter += 1
                    segments.append(.codeBlock(
                        id: "code-\(segmentCounter)",
                        language: lang,
                        code: codeBody,
                        isClosed: false
                    ))
                    break
                }
            }

            // 3. Блочная формула $$...$$
            if input[index...].hasPrefix("$$") {
                flushProse()
                let afterOpen = input.index(index, offsetBy: 2)

                if let closeRange = input.range(of: "$$", range: afterOpen..<input.endIndex) {
                    let latex = String(input[afterOpen..<closeRange.lowerBound])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    segmentCounter += 1
                    segments.append(.mathBlock(
                        id: "math-\(segmentCounter)",
                        latex: latex,
                        isClosed: true
                    ))
                    index = closeRange.upperBound
                    continue
                } else {
                    // Во время стриминга ещё не пришёл закрывающий $$:
                    // держим как прозу до закрытия, чтобы не дёргать формульный блок на каждом токене
                    proseBuffer.append(contentsOf: input[index..<input.endIndex])
                    break
                }
            }

            // 4. Блочная формула в LaTeX-нотации \[...\]
            if input[index...].hasPrefix("\\[") {
                flushProse()
                let afterOpen = input.index(index, offsetBy: 2)

                if let closeRange = input.range(of: "\\]", range: afterOpen..<input.endIndex) {
                    let latex = String(input[afterOpen..<closeRange.lowerBound])
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    segmentCounter += 1
                    segments.append(.mathBlock(
                        id: "math-\(segmentCounter)",
                        latex: latex,
                        isClosed: true
                    ))
                    index = closeRange.upperBound
                    continue
                } else {
                    proseBuffer.append(contentsOf: input[index..<input.endIndex])
                    break
                }
            }

            proseBuffer.append(input[index])
            index = input.index(after: index)
        }

        flushProse()
        return segments
    }

    private static func hasCaseInsensitivePrefix(_ text: String, at index: String.Index, prefix: String) -> Bool {
        guard let end = text.index(index, offsetBy: prefix.count, limitedBy: text.endIndex) else {
            return false
        }
        return text[index..<end].caseInsensitiveCompare(prefix) == .orderedSame
    }
}

// MARK: - Нормализатор LaTeX / TeX-формул

enum MathFormulaFormatter {
    static func formatToReadableMath(_ rawLatex: String) -> String {
        var text = rawLatex.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return "" }

        // Снимаем внешние ограничители формул
        if text.hasPrefix("$$") && text.hasSuffix("$$") && text.count >= 4 {
            text = String(text.dropFirst(2).dropLast(2)).trimmingCharacters(in: .whitespacesAndNewlines)
        } else if text.hasPrefix("\\[") && text.hasSuffix("\\]") && text.count >= 4 {
            text = String(text.dropFirst(2).dropLast(2)).trimmingCharacters(in: .whitespacesAndNewlines)
        } else if text.hasPrefix("\\(") && text.hasSuffix("\\)") && text.count >= 4 {
            text = String(text.dropFirst(2).dropLast(2)).trimmingCharacters(in: .whitespacesAndNewlines)
        } else if text.hasPrefix("$") && text.hasSuffix("$") && text.count >= 2 {
            text = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }

        // Защищаем экранированные символы до очистки фигурных скобок
        text = text.replacingOccurrences(of: "\\$", with: "\u{E001}")
        text = text.replacingOccurrences(of: "\\%", with: "\u{E002}")
        text = text.replacingOccurrences(of: "\\_", with: "\u{E003}")
        text = text.replacingOccurrences(of: "\\&", with: "\u{E004}")
        text = text.replacingOccurrences(of: "\\{", with: "\u{E005}")
        text = text.replacingOccurrences(of: "\\}", with: "\u{E006}")

        // Убираем окружения \begin{...} / \end{...} и форматируем переносы строк матриц/систем
        text = stripEnvironmentWrappers(text)
        text = text.replacingOccurrences(of: "\\\\", with: "\n")
        text = text.replacingOccurrences(of: "&", with: " ")

        // Раскрываем дроби \frac, \dfrac, \tfrac, \cfrac и корни \sqrt
        text = replaceFractions(in: text)
        text = replaceRoots(in: text)

        // Раскрываем текстовые и оформительские команды
        let unwrapCommands = [
            "\\boxed", "\\text", "\\textbf", "\\textit", "\\textrm",
            "\\mathrm", "\\mathbf", "\\mathit", "\\mathsf", "\\mathtt",
            "\\operatorname", "\\overline", "\\underline"
        ]
        for cmd in unwrapCommands {
            text = unwrapCommand(text, command: cmd, keepWrapper: false)
        }

        // Диакритические знаки над переменными
        text = replaceAccentCommand(text, command: "\\vec", combining: "\u{20D7}")
        text = replaceAccentCommand(text, command: "\\hat", combining: "\u{0302}")
        text = replaceAccentCommand(text, command: "\\bar", combining: "\u{0304}")
        text = replaceAccentCommand(text, command: "\\tilde", combining: "\u{0303}")

        // Числовые множества \mathbb{...}
        text = text.replacingOccurrences(of: "\\mathbb{R}", with: "ℝ")
        text = text.replacingOccurrences(of: "\\mathbb{N}", with: "ℕ")
        text = text.replacingOccurrences(of: "\\mathbb{Z}", with: "ℤ")
        text = text.replacingOccurrences(of: "\\mathbb{Q}", with: "ℚ")
        text = text.replacingOccurrences(of: "\\mathbb{C}", with: "ℂ")

        // Пробельные и размерные модификаторы
        text = text.replacingOccurrences(of: "\\displaystyle", with: "")
        text = text.replacingOccurrences(of: "\\textstyle", with: "")
        text = text.replacingOccurrences(of: "\\qquad", with: "   ")
        text = text.replacingOccurrences(of: "\\quad", with: "  ")
        text = text.replacingOccurrences(of: "\\,", with: " ")
        text = text.replacingOccurrences(of: "\\:", with: " ")
        text = text.replacingOccurrences(of: "\\;", with: " ")
        text = text.replacingOccurrences(of: "\\!", with: "")
        text = text.replacingOccurrences(of: "\\left", with: "")
        text = text.replacingOccurrences(of: "\\right", with: "")
        text = text.replacingOccurrences(of: "^\\circ", with: "°")
        text = text.replacingOccurrences(of: "^{\\circ}", with: "°")

        // Греческие буквы, операторы и математические символы
        let replacements: [(String, String)] = [
            ("\\varepsilon", "ε"),
            ("\\vartheta", "ϑ"),
            ("\\varphi", "φ"),
            ("\\varrho", "ϱ"),
            ("\\varpi", "ϖ"),
            ("\\alpha", "α"),
            ("\\beta", "β"),
            ("\\gamma", "γ"),
            ("\\delta", "δ"),
            ("\\epsilon", "ε"),
            ("\\zeta", "ζ"),
            ("\\eta", "η"),
            ("\\theta", "θ"),
            ("\\iota", "ι"),
            ("\\kappa", "κ"),
            ("\\lambda", "λ"),
            ("\\mu", "μ"),
            ("\\nu", "ν"),
            ("\\xi", "ξ"),
            ("\\pi", "π"),
            ("\\rho", "ρ"),
            ("\\sigma", "σ"),
            ("\\tau", "τ"),
            ("\\upsilon", "υ"),
            ("\\phi", "φ"),
            ("\\chi", "χ"),
            ("\\psi", "ψ"),
            ("\\omega", "ω"),
            ("\\Gamma", "Γ"),
            ("\\Delta", "Δ"),
            ("\\Theta", "Θ"),
            ("\\Lambda", "Λ"),
            ("\\Xi", "Ξ"),
            ("\\Pi", "Π"),
            ("\\Sigma", "Σ"),
            ("\\Phi", "Φ"),
            ("\\Psi", "Ψ"),
            ("\\Omega", "Ω"),
            ("\\leq", "≤"),
            ("\\le", "≤"),
            ("\\geq", "≥"),
            ("\\ge", "≥"),
            ("\\neq", "≠"),
            ("\\ne", "≠"),
            ("\\approx", "≈"),
            ("\\simeq", "≃"),
            ("\\cong", "≅"),
            ("\\equiv", "≡"),
            ("\\propto", "∝"),
            ("\\times", "×"),
            ("\\cdot", "·"),
            ("\\div", "÷"),
            ("\\pm", "±"),
            ("\\mp", "∓"),
            ("\\infty", "∞"),
            ("\\partial", "∂"),
            ("\\nabla", "∇"),
            ("\\sum", "∑"),
            ("\\prod", "∏"),
            ("\\oint", "∮"),
            ("\\int", "∫"),
            ("\\forall", "∀"),
            ("\\exists", "∃"),
            ("\\nexists", "∄"),
            ("\\therefore", "∴"),
            ("\\because", "∵"),
            ("\\angle", "∠"),
            ("\\degree", "°"),
            ("\\cdots", "⋯"),
            ("\\ldots", "…"),
            ("\\dots", "…"),
            ("\\rightarrow", "→"),
            ("\\longrightarrow", "⟶"),
            ("\\to", "→"),
            ("\\leftarrow", "←"),
            ("\\longleftarrow", "⟵"),
            ("\\leftrightarrow", "↔"),
            ("\\implies", "⇒"),
            ("\\Longrightarrow", "⟹"),
            ("\\iff", "⇔"),
            ("\\notin", "∉"),
            ("\\in", "∈"),
            ("\\ni", "∋"),
            ("\\subseteq", "⊆"),
            ("\\supseteq", "⊇"),
            ("\\subset", "⊂"),
            ("\\supset", "⊃"),
            ("\\cup", "∪"),
            ("\\cap", "∩"),
            ("\\emptyset", "∅"),
            ("\\varnothing", "∅"),
            ("\\land", "∧"),
            ("\\lor", "∨"),
            ("\\neg", "¬"),
            ("\\sqrt", "√")
        ]

        for (cmd, symbol) in replacements {
            text = text.replacingOccurrences(of: cmd, with: symbol)
        }

        // Степени и подстрочные индексы (одно- и многосимвольные)
        text = replaceSuperscripts(in: text)
        text = replaceSubscripts(in: text)

        // Очищаем оставшиеся группирующие фигурные скобки
        text = text.replacingOccurrences(of: "{", with: "")
        text = text.replacingOccurrences(of: "}", with: "")

        // Восстанавливаем экранированные символы
        text = text.replacingOccurrences(of: "\u{E001}", with: "$")
        text = text.replacingOccurrences(of: "\u{E002}", with: "%")
        text = text.replacingOccurrences(of: "\u{E003}", with: "_")
        text = text.replacingOccurrences(of: "\u{E004}", with: "&")
        text = text.replacingOccurrences(of: "\u{E005}", with: "{")
        text = text.replacingOccurrences(of: "\u{E006}", with: "}")

        // Нормализуем пробелы построчно, сохраняя переносы строк в системах уравнений
        let normalizedLines = text
            .components(separatedBy: "\n")
            .map { line in
                line.replacingOccurrences(of: "[ \\t]{2,}", with: " ", options: .regularExpression)
                    .trimmingCharacters(in: .whitespaces)
            }
            .filter { !$0.isEmpty }

        return normalizedLines.joined(separator: "\n")
    }

    static func normalizeInlineMathInProse(_ prose: String) -> String {
        guard prose.contains("$") || prose.contains("\\(") else { return prose }

        var result = ""
        var index = prose.startIndex

        while index < prose.endIndex {
            // Пропускаем inline-код `...`, чтобы не портить переменные вида `$PATH`
            if prose[index] == "`" {
                let searchStart = prose.index(after: index)
                if let closeTick = prose[searchStart...].firstIndex(of: "`") {
                    result.append(contentsOf: prose[index...closeTick])
                    index = prose.index(after: closeTick)
                    continue
                }
            }

            // Inline-формула \( ... \)
            if prose[index...].hasPrefix("\\(") {
                let searchStart = prose.index(index, offsetBy: 2)
                if let closeRange = prose.range(of: "\\)", range: searchStart..<prose.endIndex) {
                    let inner = String(prose[searchStart..<closeRange.lowerBound])
                    if !inner.contains("\n") && !inner.trimmingCharacters(in: .whitespaces).isEmpty {
                        result.append(formatToReadableMath(inner))
                        index = closeRange.upperBound
                        continue
                    }
                }
            }

            // Экранированный символ в тексте
            if prose[index] == "\\" {
                let next = prose.index(after: index)
                if next < prose.endIndex {
                    result.append(prose[index])
                    result.append(prose[next])
                    index = prose.index(after: next)
                    continue
                }
            }

            // Inline-формула $ ... $ с защитой от денежных сумм ($100 и $200)
            if prose[index] == "$" {
                let searchStart = prose.index(after: index)
                if searchStart < prose.endIndex && !prose[searchStart].isWhitespace && prose[searchStart] != "$" {
                    var cursor = searchStart
                    var foundClose: String.Index? = nil
                    while cursor < prose.endIndex {
                        let ch = prose[cursor]
                        if ch == "\n" {
                            break
                        }
                        if ch == "$" {
                            let prevIdx = prose.index(before: cursor)
                            let afterClose = prose.index(after: cursor)
                            let followedByDigit = afterClose < prose.endIndex && prose[afterClose].isNumber
                            if prose[prevIdx] != "\\" && !prose[prevIdx].isWhitespace && !followedByDigit {
                                foundClose = cursor
                                break
                            }
                        }
                        cursor = prose.index(after: cursor)
                    }

                    if let closeIdx = foundClose, closeIdx > searchStart {
                        let inner = String(prose[searchStart..<closeIdx])
                        let formatted = formatToReadableMath(inner)
                        result.append(formatted)
                        index = prose.index(after: closeIdx)
                        continue
                    }
                }
            }

            result.append(prose[index])
            index = prose.index(after: index)
        }

        return result
    }

    // MARK: - Вспомогательные разборщики LaTeX-конструкций

    private static func extractBalancedGroup(in text: String, from start: String.Index, open: Character = "{", close: Character = "}") -> (content: String, endIndex: String.Index)? {
        var cursor = start
        while cursor < text.endIndex && text[cursor].isWhitespace {
            cursor = text.index(after: cursor)
        }
        guard cursor < text.endIndex && text[cursor] == open else {
            return nil
        }

        var depth = 0
        var scan = cursor
        while scan < text.endIndex {
            let ch = text[scan]
            if ch == open {
                depth += 1
            } else if ch == close {
                depth -= 1
                if depth == 0 {
                    let innerStart = text.index(after: cursor)
                    let content = String(text[innerStart..<scan])
                    return (content, text.index(after: scan))
                }
            }
            scan = text.index(after: scan)
        }
        return nil
    }

    private static func stripEnvironmentWrappers(_ input: String) -> String {
        var current = input
        for tag in ["\\begin", "\\end"] {
            while let range = current.range(of: tag) {
                if let group = extractBalancedGroup(in: current, from: range.upperBound) {
                    current.replaceSubrange(range.lowerBound..<group.endIndex, with: "")
                } else {
                    break
                }
            }
        }
        return current
    }

    private static func replaceFractions(in input: String) -> String {
        var current = input
        let fracCommands = ["\\dfrac", "\\tfrac", "\\cfrac", "\\frac"]
        for cmd in fracCommands {
            while let range = current.range(of: cmd) {
                guard let numGroup = extractBalancedGroup(in: current, from: range.upperBound),
                      let denGroup = extractBalancedGroup(in: current, from: numGroup.endIndex) else {
                    break
                }
                let num = formatToReadableMath(numGroup.content)
                let den = formatToReadableMath(denGroup.content)
                let needsNumParens = num.contains { "+-*/= ".contains($0) }
                let needsDenParens = den.contains { "+-*/= ".contains($0) }
                let formattedNum = needsNumParens ? "(\(num))" : num
                let formattedDen = needsDenParens ? "(\(den))" : den
                current.replaceSubrange(range.lowerBound..<denGroup.endIndex, with: "\(formattedNum)/\(formattedDen)")
            }
        }
        return current
    }

    private static func replaceRoots(in input: String) -> String {
        var current = input
        while let range = current.range(of: "\\sqrt") {
            var cursor = range.upperBound
            var degreePrefix = "√"

            if let optGroup = extractBalancedGroup(in: current, from: cursor, open: "[", close: "]") {
                let deg = formatToReadableMath(optGroup.content)
                if deg == "3" {
                    degreePrefix = "∛"
                } else if deg == "4" {
                    degreePrefix = "∜"
                } else {
                    degreePrefix = "\(toUnicodeSuperscript(deg) ?? deg)√"
                }
                cursor = optGroup.endIndex
            }

            if let bodyGroup = extractBalancedGroup(in: current, from: cursor) {
                let body = formatToReadableMath(bodyGroup.content)
                let formattedBody = body.count > 1 ? "(\(body))" : body
                current.replaceSubrange(range.lowerBound..<bodyGroup.endIndex, with: "\(degreePrefix)\(formattedBody)")
            } else {
                current.replaceSubrange(range, with: degreePrefix)
            }
        }
        return current
    }

    private static func replaceAccentCommand(_ input: String, command: String, combining: String) -> String {
        var current = input
        while let range = current.range(of: command) {
            guard let group = extractBalancedGroup(in: current, from: range.upperBound) else {
                break
            }
            let inner = group.content.trimmingCharacters(in: .whitespaces)
            let accented = inner.isEmpty ? "" : "\(inner)\(combining)"
            current.replaceSubrange(range.lowerBound..<group.endIndex, with: accented)
        }
        return current
    }

    private static func unwrapCommand(_ input: String, command: String, keepWrapper: Bool) -> String {
        var current = input
        while let range = current.range(of: command) {
            guard let group = extractBalancedGroup(in: current, from: range.upperBound) else {
                break
            }
            let replacement = keepWrapper ? "[\(group.content)]" : group.content
            current.replaceSubrange(range.lowerBound..<group.endIndex, with: replacement)
        }
        return current
    }

    private static func toUnicodeSuperscript(_ value: String) -> String? {
        let map: [Character: Character] = [
            "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
            "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
            "+": "⁺", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾",
            "n": "ⁿ", "i": "ⁱ", "x": "ˣ", "y": "ʸ"
        ]
        var out = ""
        for ch in value {
            if ch == " " { continue }
            guard let mapped = map[ch] else { return nil }
            out.append(mapped)
        }
        return out.isEmpty ? nil : out
    }

    private static func toUnicodeSubscript(_ value: String) -> String? {
        let map: [Character: Character] = [
            "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
            "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
            "+": "₊", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
            "a": "ₐ", "e": "ₑ", "o": "ₒ", "x": "ₓ", "h": "ₕ",
            "k": "ₖ", "l": "ₗ", "m": "ₘ", "n": "ₙ", "p": "ₚ",
            "s": "ₛ", "t": "ₜ", "i": "ᵢ", "j": "ⱼ", "r": "ᵣ",
            "u": "ᵤ", "v": "ᵥ"
        ]
        var out = ""
        for ch in value {
            if ch == " " { continue }
            guard let mapped = map[ch] else { return nil }
            out.append(mapped)
        }
        return out.isEmpty ? nil : out
    }

    private static func replaceSuperscripts(in text: String) -> String {
        var current = text
        while let caretIdx = current.firstIndex(of: "^") {
            let afterCaret = current.index(after: caretIdx)
            guard afterCaret < current.endIndex else { break }

            if current[afterCaret] == "{",
               let group = extractBalancedGroup(in: current, from: afterCaret) {
                let inner = group.content.trimmingCharacters(in: .whitespaces)
                if let sup = toUnicodeSuperscript(inner) {
                    current.replaceSubrange(caretIdx..<group.endIndex, with: sup)
                } else {
                    current.replaceSubrange(caretIdx..<group.endIndex, with: "^(\(inner))")
                }
            } else {
                let ch = current[afterCaret]
                let nextIdx = current.index(after: afterCaret)
                if let sup = toUnicodeSuperscript(String(ch)) {
                    current.replaceSubrange(caretIdx..<nextIdx, with: sup)
                } else {
                    // Заменяем ^ на маркер чтобы не зациклиться
                    current.replaceSubrange(caretIdx...caretIdx, with: "\u{E007}")
                }
            }
        }
        return current.replacingOccurrences(of: "\u{E007}", with: "^")
    }

    private static func replaceSubscripts(in text: String) -> String {
        var current = text
        while let underIdx = current.firstIndex(of: "_") {
            let afterUnder = current.index(after: underIdx)
            guard afterUnder < current.endIndex else { break }

            if current[afterUnder] == "{",
               let group = extractBalancedGroup(in: current, from: afterUnder) {
                let inner = group.content.trimmingCharacters(in: .whitespaces)
                if let sub = toUnicodeSubscript(inner) {
                    current.replaceSubrange(underIdx..<group.endIndex, with: sub)
                } else {
                    current.replaceSubrange(underIdx..<group.endIndex, with: "\u{E008}\(inner)")
                }
            } else {
                let ch = current[afterUnder]
                let nextIdx = current.index(after: afterUnder)
                if let sub = toUnicodeSubscript(String(ch)) {
                    current.replaceSubrange(underIdx..<nextIdx, with: sub)
                } else {
                    current.replaceSubrange(underIdx...underIdx, with: "\u{E008}")
                }
            }
        }
        return current.replacingOccurrences(of: "\u{E008}", with: "_")
    }
}

// MARK: - SwiftUI Компонент рендеринга контента сообщения

struct MessageRendererView: View {
    let text: String
    let styleName: String
    let isStreaming: Bool
    var onCopyCodeBlock: ((String) -> Void)? = nil

    private var style: MessageRenderStyle {
        MessageRenderStyle(rawStyle: styleName)
    }

    private var segments: [MessageSegment] {
        MessageContentParser.parse(text, isStreaming: isStreaming)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(segments) { segment in
                switch segment {
                case .thinkingBlock(_, let content, let isClosed):
                    ThinkingBlockView(
                        content: content,
                        isClosed: isClosed,
                        style: style
                    )
                case .prose(_, let proseText):
                    ProseBlockView(
                        text: proseText,
                        style: style,
                        isStreaming: isStreaming
                    )
                case .codeBlock(_, let language, let code, let isClosed):
                    CodeBlockView(
                        language: language,
                        code: code,
                        isClosed: isClosed,
                        style: style,
                        onCopy: onCopyCodeBlock
                    )
                case .mathBlock(_, let latex, let isClosed):
                    MathBlockView(
                        latex: latex,
                        isClosed: isClosed,
                        style: style
                    )
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Сворачиваемый блок рассуждений (<think>...</think>)

private struct ThinkingBlockView: View {
    let content: String
    let isClosed: Bool
    let style: MessageRenderStyle

    @State private var isExpanded: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeInOut(duration: 0.18)) {
                    isExpanded.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isClosed ? "brain.head.profile" : "sparkles")
                        .font(.caption)
                        .foregroundColor(.secondary)

                    Text(isClosed ? "Thinking" : "Thinking…")
                        .font(.caption.weight(.medium))
                        .foregroundColor(.secondary)

                    if !isClosed {
                        ProgressView()
                            .scaleEffect(0.65)
                            .frame(width: 12, height: 12)
                    }

                    Spacer()

                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isExpanded && !content.isEmpty {
                Text(verbatim: content)
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 2)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(Color.secondary.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
}

// MARK: - Блок обычного текста / Markdown

private struct ProseBlockView: View {
    let text: String
    let style: MessageRenderStyle
    let isStreaming: Bool

    var body: some View {
        if style == .none {
            Text(verbatim: text)
                .font(.body)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            let normalized = MathFormulaFormatter.normalizeInlineMathInProse(text)
            let formatted = formatMarkdownLines(normalized)
            Text(formatted)
                .font(.body)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func formatMarkdownLines(_ raw: String) -> AttributedString {
        let lines = raw.components(separatedBy: "\n")
        var processedLines: [String] = []
        processedLines.reserveCapacity(lines.count)

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // Горизонтальный разделитель Markdown (---, ***, ___)
            if trimmed.range(of: "^([-*_])\\1{2,}$", options: .regularExpression) != nil {
                processedLines.append("────────────────────")
                continue
            }

            // Строка-разделитель таблицы Markdown (| :--- | :---: |)
            if trimmed.hasPrefix("|") && trimmed.range(of: "^\\|[\\s:\\-\\|]+\\|?$", options: .regularExpression) != nil {
                continue
            }

            // Строка таблицы Markdown (| Col 1 | Col 2 |)
            if trimmed.hasPrefix("|") && trimmed.hasSuffix("|") && trimmed.count > 2 {
                let cells = trimmed
                    .dropFirst()
                    .dropLast()
                    .components(separatedBy: "|")
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                processedLines.append("│ " + cells.joined(separator: "  │  ") + " │")
                continue
            }

            if let hashRange = trimmed.range(of: "^#{1,6}\\s+", options: .regularExpression) {
                let hashesCount = trimmed[hashRange].filter { $0 == "#" }.count
                let headingTitle = String(trimmed[hashRange.upperBound...]).trimmingCharacters(in: .whitespaces)
                switch style {
                case .docC:
                    processedLines.append(hashesCount <= 2 ? "**\(headingTitle.uppercased())**" : "**\(headingTitle)**")
                case .gitHub, .basic:
                    processedLines.append("**\(headingTitle)**")
                case .none:
                    processedLines.append(headingTitle)
                }
                continue
            }

            if let bulletRange = trimmed.range(of: "^[-*]\\s+", options: .regularExpression) {
                let itemText = String(trimmed[bulletRange.upperBound...])
                let bulletChar = style == .docC ? "▪" : "•"
                processedLines.append("\(bulletChar) \(itemText)")
                continue
            }

            if trimmed.hasPrefix("> ") {
                let quoteText = String(trimmed.dropFirst(2))
                processedLines.append("│ *\(quoteText)*")
                continue
            }

            processedLines.append(line)
        }

        let joined = processedLines.joined(separator: "\n")
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: .inlineOnlyPreservingWhitespace
        )

        if var attr = try? AttributedString(markdown: joined, options: options) {
            if style == .docC {
                attr.foregroundColor = .primary
            }
            return attr
        }

        return AttributedString(joined)
    }
}

// MARK: - Блок кода

private struct CodeBlockView: View {
    let language: String?
    let code: String
    let isClosed: Bool
    let style: MessageRenderStyle
    var onCopy: ((String) -> Void)?

    @State private var copied = false
    @State private var copyResetTask: DispatchWorkItem?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text((language?.isEmpty == false ? language! : "code").uppercased())
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(.secondary)

                Spacer()

                if !isClosed {
                    Text("stream")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                } else if let onCopy {
                    Button {
                        onCopy(code)
                        copyResetTask?.cancel()
                        withAnimation(.easeInOut(duration: 0.15)) {
                            copied = true
                        }
                        let task = DispatchWorkItem {
                            withAnimation(.easeInOut(duration: 0.15)) {
                                copied = false
                            }
                        }
                        copyResetTask = task
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: task)
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                                .font(.caption2)
                            Text(copied ? "OK" : "Copy")
                                .font(.caption2)
                        }
                        .foregroundColor(copied ? .green : .secondary)
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(Color.secondary.opacity(0.08))

            ScrollView(.horizontal, showsIndicators: false) {
                Text(verbatim: code)
                    .font(.system(.callout, design: .monospaced))
                    .foregroundColor(.primary)
                    .textSelection(.enabled)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 8)
            }
        }
        .background(style.codeBackground)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(Color.secondary.opacity(0.18), lineWidth: 0.8)
        )
    }
}

// MARK: - Блочная формула ($$...$$ или \[...\])

private struct MathBlockView: View {
    let latex: String
    let isClosed: Bool
    let style: MessageRenderStyle

    private var formattedFormula: String {
        MathFormulaFormatter.formatToReadableMath(latex)
    }

    private var isMultiline: Bool {
        formattedFormula.contains("\n")
    }

    var body: some View {
        VStack(alignment: .center, spacing: 4) {
            ScrollView(.horizontal, showsIndicators: false) {
                Text(verbatim: formattedFormula)
                    .font(.system(.body, design: .serif).weight(.medium))
                    .multilineTextAlignment(isMultiline ? .leading : .center)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: isMultiline ? .leading : .center)
            }

            if !isClosed {
                Text("...")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(style.mathBlockBackground)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(style.mathBlockBorder, lineWidth: 1)
        )
    }
}
