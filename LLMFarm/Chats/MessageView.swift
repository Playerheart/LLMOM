//
//  MessageView.swift
//  LLMFarm
//

import SwiftUI

struct MessageView: View {
    var message: Message
    @Binding var chatStyle: String
    var status: String? = nil
    var currentModel: String = "LLM"

    @State private var copiedAll: Bool = false
    @State private var copiedCode: Bool = false
    @State private var copyAllResetTask: DispatchWorkItem?
    @State private var copyCodeResetTask: DispatchWorkItem?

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

    private struct SpeakMessageButton: View {
        let message: Message
        let isPredicting: Bool
        @ObservedObject private var voiceManager = VoiceAssistantManager.shared

        private var isSpeakingThisMessage: Bool {
            voiceManager.isSpeaking && voiceManager.speakingMessageID == message.id
        }

        var body: some View {
            Button {
                voiceManager.toggleSpeak(
                    text: message.text,
                    messageID: message.id,
                    isPredicting: isPredicting
                )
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
    }

    private struct MessageContentView: View {
        var message: Message
        @Binding var chatStyle: String
        var status: String?
        var sender: Message.Sender
        var onCopySingleCode: ((String) -> Void)? = nil
        @State private var showRag = false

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
                VStack(alignment: .leading, spacing: 6) {
                    if !message.header.isEmpty {
                        Text(verbatim: message.header)
                            .font(.footnote)
                            .foregroundColor(Color.gray)
                            .textSelection(.enabled)
                    }
                    MessageImage(message: message)
                    if sender == .user_rag {
                        VStack(alignment: .leading, spacing: 4) {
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
                        MessageRendererView(
                            text: message.text,
                            styleName: chatStyle,
                            isStreaming: true,
                            onCopyCodeBlock: onCopySingleCode
                        )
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
                    MessageRendererView(
                        text: message.text,
                        styleName: chatStyle,
                        isStreaming: false,
                        onCopyCodeBlock: onCopySingleCode
                    )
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
                    status: status,
                    sender: message.sender,
                    onCopySingleCode: { snippet in
                        copyToClipboard(snippet)
                    }
                )
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
                .background(
                    RoundedRectangle(cornerRadius: 16, style: .continuous)
                        .fill(message.sender == .user ? Color.accentColor.opacity(0.16) : Color.secondary.opacity(0.13))
                )

                if message.sender == .system && (isCurrentlyPredicting || isPredictedFinished) {
                    HStack(spacing: 14) {
                        SpeakMessageButton(message: message, isPredicting: isCurrentlyPredicting)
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
        MessageView.extractCodeBlocks(from: MessageView.cleanTextForCopy(message.text))
    }

    private var copyAllButton: some View {
        Button {
            let cleaned = MessageView.cleanTextForCopy(message.text)
            copyToClipboard(cleaned)
            copyAllResetTask?.cancel()
            withAnimation(.easeInOut(duration: 0.15)) {
                copiedAll = true
            }
            let task = DispatchWorkItem {
                withAnimation(.easeInOut(duration: 0.15)) {
                    copiedAll = false
                }
            }
            copyAllResetTask = task
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: task)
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
            copyCodeResetTask?.cancel()
            withAnimation(.easeInOut(duration: 0.15)) {
                copiedCode = true
            }
            let task = DispatchWorkItem {
                withAnimation(.easeInOut(duration: 0.15)) {
                    copiedCode = false
                }
            }
            copyCodeResetTask = task
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: task)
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

    static func cleanTextForCopy(_ text: String) -> String {
        var result = text
        if let regex = try? NSRegularExpression(
            pattern: "<think>[\\s\\S]*?</think>\\s*",
            options: [.caseInsensitive]
        ) {
            let range = NSRange(result.startIndex..., in: result)
            result = regex.stringByReplacingMatches(in: result, options: [], range: range, withTemplate: "")
        }
        if let unclosedRange = result.range(of: "<think>", options: [.caseInsensitive]) {
            let prefix = String(result[..<unclosedRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !prefix.isEmpty {
                result = prefix
            } else {
                result = result.replacingOccurrences(of: "<think>", with: "", options: [.caseInsensitive])
            }
        }
        let trimmed = result.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? text.trimmingCharacters(in: .whitespacesAndNewlines) : trimmed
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
