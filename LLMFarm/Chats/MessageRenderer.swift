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
    case prose(id: String, text: String)
    case codeBlock(id: String, language: String?, code: String, isClosed: Bool)
    case mathBlock(id: String, latex: String, isClosed: Bool)

    var id: String {
        switch self {
        case .prose(let id, _),
             .codeBlock(let id, _, _, _),
             .mathBlock(let id, _, _):
            return id
        }
    }
}

// MARK: - Парсер текста на блоки (проза / код / блочные формулы)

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
                segments.append(.prose(id: "prose-\(segmentCounter)", text: proseBuffer))
            }
            proseBuffer = ""
        }

        while index < input.endIndex {
            // 1. Блок кода ```...```
            if input[index...].hasPrefix("```") {
                flushProse()
                let afterFence = input.index(index, offsetBy: 3)

                // Извлекаем язык на первой строке блока, если он есть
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
                    // Незакрытый блок кода во время стриминга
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

            // 2. Блочная формула $$...$$
            if input[index...].hasPrefix("$$") { flushProse() let afterOpen = input.index(index, offsetBy: 2)                  if let closeRange = input.range(of: "$$", range: afterOpen..<input.endIndex) {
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

            proseBuffer.append(input[index])
            index = input.index(after: index)
        }

        flushProse()
        return segments
    }
}

// MARK: - Нормализатор LaTeX / TeX-формул (задел под будущий Math/KaTeX движок)

enum MathFormulaFormatter {
    /// Преобразует формулу в читаемый вид для нативного рендера (строчного и блочного).
    /// В будущем сюда или в отдельный MathBlockView можно подключить KaTeX / MathJax.
    static func formatToReadableMath(_ rawLatex: String) -> String {
        var text = rawLatex.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return "" }

        // Убираем внешние $ или $$ если случайно попали внутрь
        if text.hasPrefix("$$") && text.hasSuffix("$$") && text.count >= 4 {
            text = String(text.dropFirst(2).dropLast(2)).trimmingCharacters(in: .whitespacesAndNewlines)
        } else if text.hasPrefix("$") && text.hasSuffix("$") && text.count >= 2 {
            text = String(text.dropFirst().dropLast()).trimmingCharacters(in: .whitespacesAndNewlines)
        }

        // Раскрываем \boxed{...} и \text{...} / \mathrm{...} / \operatorname{...}
        text = unwrapCommand(text, command: "\\boxed", keepWrapper: false)
        text = unwrapCommand(text, command: "\\text", keepWrapper: false)
        text = unwrapCommand(text, command: "\\mathrm", keepWrapper: false)
        text = unwrapCommand(text, command: "\\mathbf", keepWrapper: false)
        text = unwrapCommand(text, command: "\\operatorname", keepWrapper: false)

        // Убираем декоративные пробелы и выравнивание
        text = text.replacingOccurrences(of: "\\qquad", with: "   ")
        text = text.replacingOccurrences(of: "\\quad", with: "  ")
        text = text.replacingOccurrences(of: "\\,", with: " ")
        text = text.replacingOccurrences(of: "\\;", with: " ")
        text = text.replacingOccurrences(of: "\\!", with: "")
        text = text.replacingOccurrences(of: "\\left", with: "")
        text = text.replacingOccurrences(of: "\\right", with: "")

        // Частые математические символы и операторы
        let replacements: [(String, String)] = [
            ("\\pi", "π"),
            ("\\rho", "ρ"),
            ("\\theta", "θ"),
            ("\\phi", "φ"),
            ("\\varphi", "φ"),
            ("\\alpha", "α"),
            ("\\beta", "β"),
            ("\\gamma", "γ"),
            ("\\delta", "δ"),
            ("\\lambda", "λ"),
            ("\\mu", "μ"),
            ("\\sigma", "σ"),
            ("\\omega", "ω"),
            ("\\Omega", "Ω"),
            ("\\Delta", "Δ"),
            ("\\Sigma", "Σ"),
            ("\\le", "≤"),
            ("\\leq", "≤"),
            ("\\ge", "≥"),
            ("\\geq", "≥"),
            ("\\ne", "≠"),
            ("\\neq", "≠"),
            ("\\approx", "≈"),
            ("\\equiv", "≡"),
            ("\\times", "×"),
            ("\\cdot", "·"),
            ("\\div", "÷"),
            ("\\pm", "±"),
            ("\\mp", "∓"),
            ("\\infty", "∞"),
            ("\\rightarrow", "→"),
            ("\\to", "→"),
            ("\\leftarrow", "←"),
            ("\\implies", "⇒"),
            ("\\iff", "⇔"),
            ("\\in", "∈"),
            ("\\notin", "∉"),
            ("\\subset", "⊂"),
            ("\\cup", "∪"),
            ("\\cap", "∩"),
            ("\\sqrt", "√")
        ]

        for (cmd, symbol) in replacements {
            text = text.replacingOccurrences(of: cmd, with: symbol)
        }

        // Простые степени в фигурных скобках: ^{2} -> ², ^{n} -> ^n
        text = replaceBracedSuperscripts(in: text)

        // Убираем лишние фигурные скобки вокруг одиночных выражений
        text = text.replacingOccurrences(of: "{", with: "")
        text = text.replacingOccurrences(of: "}", with: "")

        // Схлопываем лишние пробелы, сохраняя переносы строк
        text = text
            .replacingOccurrences(of: "[ \\t]{2,}", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        return text
    }

    /// Преобразует inline-формулы `$...$` внутри обычного текста в читаемый вид.
    static func normalizeInlineMathInProse(_ prose: String) -> String {
        guard prose.contains("$") else { return prose }

        var result = ""
        var index = prose.startIndex

        while index < prose.endIndex {
            if prose[index] == "\\" {
                let next = prose.index(after: index)
                if next < prose.endIndex {
                    result.append(prose[index])
                    result.append(prose[next])
                    index = prose.index(after: next)
                    continue
                }
            }

            if prose[index] == "$" {
                let searchStart = prose.index(after: index)
                // Ищем закрывающий одиночный $ на той же строке
                var cursor = searchStart
                var foundClose: String.Index? = nil
                while cursor < prose.endIndex {
                    let ch = prose[cursor]
                    if ch == "\n" {
                        break
                    }
                    if ch == "$" {
                        // Проверяем, не экранирован ли он
                        let prevIdx = prose.index(before: cursor)
                        if prose[prevIdx] != "\\" {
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

            result.append(prose[index])
            index = prose.index(after: index)
        }

        return result
    }

    private static func unwrapCommand(_ input: String, command: String, keepWrapper: Bool) -> String {
        var current = input
        while let range = current.range(of: command) {
            var afterCmd = range.upperBound
            while afterCmd < current.endIndex && current[afterCmd].isWhitespace {
                afterCmd = current.index(after: afterCmd)
            }
            guard afterCmd < current.endIndex && current[afterCmd] == "{" else {
                break
            }

            let braceStart = afterCmd
            var depth = 0
            var braceEnd: String.Index? = nil
            var scan = braceStart

            while scan < current.endIndex {
                let ch = current[scan]
                if ch == "{" {
                    depth += 1
                } else if ch == "}" {
                    depth -= 1
                    if depth == 0 {
                        braceEnd = scan
                        break
                    }
                }
                scan = current.index(after: scan)
            }

            guard let endIdx = braceEnd else { break }
            let insideStart = current.index(after: braceStart)
            let inside = String(current[insideStart..<endIdx])
            let replacement = keepWrapper ? "[\(inside)]" : inside
            current.replaceSubrange(range.lowerBound...endIdx, with: replacement)
        }
        return current
    }

    private static func replaceBracedSuperscripts(in text: String) -> String {
        let map: [String: String] = [
            "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
            "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
            "+": "⁺", "-": "⁻", "n": "ⁿ", "i": "ⁱ"
        ]
        var result = text
        for (key, sup) in map {
            result = result.replacingOccurrences(of: "^{\(key)}", with: sup)
            result = result.replacingOccurrences(of: "^\(key)", with: sup)
        }
        return result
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

            // Заголовки # ... ###### -> выделяем в зависимости от стиля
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

            // Маркированные списки -, * -> аккуратный маркер
            if let bulletRange = trimmed.range(of: "^[-*]\\s+", options: .regularExpression) {
                let itemText = String(trimmed[bulletRange.upperBound...])
                let bulletChar = style == .docC ? "▪" : "•"
                processedLines.append("\(bulletChar) \(itemText)")
                continue
            }

            // Цитаты > ...
            if trimmed.hasPrefix("> ") {
                let quoteText = String(trimmed.dropFirst(2))
                processedLines.append("│ *\(quoteText)*")
                continue
            }

            processedLines.append(line)
        }

        let joined = processedLines.joined(separator: "\n")
        let options = AttributedString.MarkdownParsingOptions(
            interpretedSyntax: isStreaming
                ? .inlineOnlyPreservingWhitespace
                : .inlineOnlyPreservingWhitespace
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
                        withAnimation(.easeInOut(duration: 0.15)) {
                            copied = true
                        }
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                            withAnimation(.easeInOut(duration: 0.15)) {
                                copied = false
                            }
                        }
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

// MARK: - Блочная формула ($$...$$)

private struct MathBlockView: View {
    let latex: String
    let isClosed: Bool
    let style: MessageRenderStyle

    private var formattedFormula: String {
        MathFormulaFormatter.formatToReadableMath(latex)
    }

    var body: some View {
        VStack(alignment: .center, spacing: 4) {
            Text(verbatim: formattedFormula)
                .font(.system(.body, design: .serif).weight(.medium))
                .multilineTextAlignment(.center)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity)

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
