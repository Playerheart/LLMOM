//
// MessageView.swift
// LLMFarm
//

import SwiftUI
import MarkdownUI

struct MessageView: View {
    var message: Message
    @Binding var chatStyle: String
    @State var status: String?
    var currentModel: String = "LLM"

    @ObservedObject private var voiceManager = VoiceAssistantManager.shared
    @State private var copiedAll: Bool = false
    @State private var copiedCode: Bool = false

    private struct SenderView: View {
        var sender: Message.Sender
        var current_model: String = "LLM"

        var body: some View {
            switch sender {
            case .user:
                Text("message.sender.you")
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(.secondary)
            case .user_rag:
                Label("RAG", systemImage: "doc.text.magnifyingglass")
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(.accentColor)
            case .system:
                Text(current_model)
                    .font(.caption2.weight(.semibold))
                    .foregroundColor(.accentColor)
            }
        }
    }

    private struct MessageContentView: View {
        var message: Message
        @Binding var chatStyle: String
        @Binding var status: String?
        var sender: Message.Sender
        @State var showRag = false

        /// Нормализует нестандартные или неполные Markdown-конструкции от LLM, чтобы MarkdownUI корректно рендерил заголовки и жирный текст без сырых `**` и `###`.
        private func normalizeMarkdownForDisplay(_ raw: String) -> String {
            var lines = raw.components(separatedBy: "\n")
            var inCodeBlock = false

            for i in 0..<lines.count {
                let trimmed = lines[i].trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("```") {
                    inCodeBlock.toggle()
                    continue
                }
                if inCodeBlock { continue }

                // Исправляем заголовки без пробела после решёток (например, "###Заголовок" -> "### Заголовок")
                lines[i] = lines[i].replacingOccurrences(
                    of: "^(\\s{0,3}#{1,6})([^#\\s])",
                    with: "$1 $2",
                    options: .regularExpression
                )

                // Исправляем пробелы внутри парных звёздочек ("** текст **" -> "**текст**")
                lines[i] = lines[i].replacingOccurrences(
                    of: "\\*\\*\\s+([^*]+?)\\s+\\*\\*",
                    with: "**$1**",
                    options: .regularExpression
                )
            }

            var result = lines.joined(separator: "\n")
            // Если после завершения ответа осталась висящая непарная пара "**", убираем её, чтобы она не торчала сырым символом
            let boldTokenCount = result.components(separatedBy: "**").count - 1
            if boldTokenCount % 2 != 0, let lastRange = result.range(of: "**", options: .backwards) {
                result.removeSubrange(lastRange)
            }
            return result
        }

        /// Очищает текст от сырых Markdown-разметок (`**`, `###`, `` ` ``) для режима «Обычный текст» (`None`) и живого стриминга.
        private func stripRawMarkdownMarkers(_ raw: String) -> String {
            var text = raw
            text = text.replacingOccurrences(of: "(?m)^\\s{0,3}#{1,6}\\s*", with: "", options: .regularExpression)
            text = text.replacingOccurrences(of: "\\*\\*([^*]+)\\*\\*", with: "$1", options: .regularExpression)
            text = text.replacingOccurrences(of: "__([^_]+)__", with: "$1", options: .regularExpression)
            text = text.replacingOccurrences(of: "**", with: "")
            return text
        }

        @ViewBuilder
        private func styledMarkdownView(_ text: String) -> some View {
            let normalized = normalizeMarkdownForDisplay(text)
            switch chatStyle {
            case "None":
                Text(verbatim: stripRawMarkdownMarkers(normalized)).textSelection(.enabled)
            case "Basic":
                Markdown(normalized).markdownTheme(.basic).textSelection(.enabled)
            case "GitHub":
                Markdown(normalized).markdownTheme(.gitHub).textSelection(.enabled)
            default:
                // По умолчанию (включая "DocC" и пустое значение) всегда рендерим красивый Markdown
                Markdown(normalized).markdownTheme(.docC).textSelection(.enabled)
            }
        }

        var body: some View {
            switch message.state {
            case .none:
                HStack(spacing: 8) {
                    ProgressView()
                        .scaleEffect(0.78)
                    if let statusText = status, !statusText.isEmpty {
                        Text(statusText)
                            .font(.footnote)
                            .foregroundColor(.secondary)
                    }
                }

            case .error:
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.footnote)
                        .foregroundColor(.red)
                        .padding(.top, 2)
                    Text(verbatim: message.text)
                        .foregroundColor(Color.red)
                        .textSelection(.enabled)
                }

            case .typed:
                VStack(alignment: .leading) {
                    if !message.header.isEmpty {
                        Text(verbatim: message.header)
                            .font(.footnote)
                            .foregroundColor(Color.gray)
                            .textSelection(.enabled)
                    }
                    MessageImage(message: message)
                    if sender == .user_rag {
                        VStack(alignment: .leading) {
                            Button {
                                showRag.toggle()
                            } label: {
                                Text(showRag ? "message.hide" : "message.showText")
                                    .font(.footnote)
                            }
                            .buttonStyle(.borderless)
                            if showRag {
                                Text(verbatim: message.text)
                                    .font(.footnote)
                                    .textSelection(.enabled)
                            }
                        }
                    } else {
                        Text(verbatim: message.text)
                            .textSelection(.enabled)
                    }
                }

            case .predicting:
                VStack(alignment: .leading, spacing: 6) {
                    if !message.text.isEmpty {
                        // Во время стриминга убираем сырые символы ** и ###, чтобы текст выглядел аккуратно ещё до финального рендера MarkdownUI
                        Text(verbatim: stripRawMarkdownMarkers(message.text))
                            .font(.body)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                    HStack(spacing: 6) {
                        ProgressView()
                            .scaleEffect(0.72)
                            .frame(width: 14, height: 14)
                        Text("chat.status.generating")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
                }

            case .predicted(totalSecond: let totalSecond):
                VStack(alignment: .leading, spacing: 6) {
                    styledMarkdownView(message.text)
                    HStack(spacing: 5) {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.caption2)
                            .foregroundColor(.green)
                        if message.tokens_count == 0 {
                            Text(String(
                                format: NSLocalizedString("message.stats.timeAndSpeed", comment: ""),
                                totalSecond,
                                message.tok_sec
                            ))
                            .font(.caption2)
                            .foregroundColor(.secondary)
                            .monospacedDigit()
                        } else {
                            Text(String(
                                format: NSLocalizedString("message.stats.tokensTimeSpeed", comment: ""),
                                message.tokens_count,
                                totalSecond,
                                message.tok_sec
                            ))
                            .font(.caption2)
                            .foregroundColor(.secondary)
                            .monospacedDigit()
                        }
                    }
                }
            }
        }
    }

    private var isSpeakingThisMessage: Bool {
        voiceManager.isSpeaking && voiceManager.speakingMessageID == message.id
    }

    private var isCurrentlyPredicting: Bool {
        if case .predicting = message.state {
            return true
        }
        return false
    }

    private var isPredictedFinished: Bool {
        if case .predicted = message.state {
            return true
        }
        return false
    }

    var body: some View {
        HStack {
            if message.sender == .user {
                Spacer(minLength: 36)
            }

            VStack(alignment: message.sender == .user ? .trailing : .leading, spacing: 4) {
                SenderView(sender: message.sender, current_model: currentModel)

                MessageContentView(
                    message: message,
                    chatStyle: $chatStyle,
                    status: $status,
                    sender: message.sender
                )
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(message.sender == .user ? Color.accentColor.opacity(0.16) : Color.secondary.opacity(0.13))
                )

                if message.sender == .system && (isCurrentlyPredicting || isPredictedFinished) {
                    HStack(spacing: 14) {
                        speakButton
                        if isPredictedFinished {
                            copyAllButton
                            if !codeBlocks.isEmpty {
                                copyCodeButton
                            }
                        }
                        Spacer()
                    }
                    .padding(.top, 2)
                }
            }

            if message.sender != .user {
                Spacer(minLength: 24)
            }
        }
    }

    private var codeBlocks: [String] {
        MessageView.extractCodeBlocks(from: message.text)
    }

    private var speakButton: some View {
        Button {
            voiceManager.toggleSpeak(text: message.text, messageID: message.id, isPredicting: isCurrentlyPredicting)
        } label: {
            HStack(spacing: 4) {
                Image(systemName: isSpeakingThisMessage ? "stop.circle.fill" : "speaker.wave.2")
                    .font(.footnote)
                    .foregroundColor(isSpeakingThisMessage ? .accentColor : .secondary)
                Text(LocalizedStringKey(isSpeakingThisMessage ? "message.voice.stop" : "message.voice.speak"))
                    .font(.caption2)
                    .foregroundColor(isSpeakingThisMessage ? .accentColor : .secondary)
            }
        }
        .buttonStyle(.plain)
    }

    private var copyAllButton: some View {
        Button {
            copyToClipboard(message.text)
            withAnimation(.easeInOut(duration: 0.15)) {
                copiedAll = true
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                withAnimation(.easeInOut(duration: 0.15)) {
                    copiedAll = false
                }
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: copiedAll ? "checkmark" : "doc.on.doc")
                    .font(.footnote)
                    .foregroundColor(copiedAll ? .green : .secondary)
                Text(LocalizedStringKey(copiedAll ? "message.copied.all" : "message.copy.all"))
                    .font(.caption2)
                    .foregroundColor(copiedAll ? .green : .secondary)
            }
        }
        .buttonStyle(.plain)
    }

    private var copyCodeButton: some View {
        Button {
            let code = codeBlocks.joined(separator: "\n\n")
            copyToClipboard(code)
            withAnimation(.easeInOut(duration: 0.15)) {
                copiedCode = true
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                withAnimation(.easeInOut(duration: 0.15)) {
                    copiedCode = false
                }
            }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: copiedCode ? "checkmark" : "chevron.left.forwardslash.chevron.right")
                    .font(.footnote)
                    .foregroundColor(copiedCode ? .green : .secondary)
                Text(LocalizedStringKey(copiedCode ? "message.copied.code" : "message.copy.code"))
                    .font(.caption2)
                    .foregroundColor(copiedCode ? .green : .secondary)
            }
        }
        .buttonStyle(.plain)
    }

    private func copyToClipboard(_ text: String) {
        #if os(macOS)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        #else
        UIPasteboard.general.string = text
        #endif
    }

    static func extractCodeBlocks(from text: String) -> [String] {
        var blocks: [String] = []
        let lines = text.components(separatedBy: "\n")
        var inCode = false
        var current: [String] = []

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if inCode {
                    if !current.isEmpty {
                        blocks.append(current.joined(separator: "\n"))
                    }
                    current = []
                    inCode = false
                } else {
                    inCode = true
                    current = []
                }
            } else if inCode {
                current.append(line)
            }
        }

        if inCode && !current.isEmpty {
            blocks.append(current.joined(separator: "\n"))
        }

        return blocks
    }
}
