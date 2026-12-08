//
//  MessageView.swift
//  LLMFarm
//

import SwiftUI
import MarkdownUI

struct MessageView: View {
    let message: Message
    var chatStyle: String = "Basic"
    var onRegenerate: (() -> Void)? = nil

    @State private var copied: Bool = false

    private var isUser: Bool {
        message.sender == .user || message.sender == .user_rag
    }

    private var isStreaming: Bool {
        message.state == .predicting
    }

    var body: some View {
        HStack(alignment: .bottom, spacing: 8) {
            if isUser {
                Spacer(minLength: 42)
            }

            VStack(alignment: isUser ? .trailing : .leading, spacing: 6) {
                bubbleContent

                if !isStreaming && !message.text.isEmpty {
                    footerBar
                }
            }

            if !isUser {
                Spacer(minLength: 24)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 3)
    }

    @ViewBuilder
    private var bubbleContent: some View {
        VStack(alignment: .leading, spacing: 8) {
            if isUser {
                Text(message.text)
                    .font(.body)
                    .foregroundColor(.white)
                    .textSelection(.enabled)
            } else if message.text.isEmpty && isStreaming {
                ThreeDots()
                    .padding(.vertical, 4)
            } else {
                StreamingMessageTextView(
                    text: message.text,
                    isStreaming: isStreaming,
                    chatStyle: chatStyle
                )
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(isUser ? Color.accentColor : Color(UIColor.secondarySystemBackground))
        )
    }

    private var footerBar: some View {
        HStack(spacing: 12) {
            if !isUser && message.tok_sec > 0 {
                Text(String(format: "%.2f t/s", message.tok_sec))
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }

            Button {
                UIPasteboard.general.string = message.text
                copied = true
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                    copied = false
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    Text(NSLocalizedString(copied ? "message.copied.all" : "message.copy.all", comment: ""))
                }
                .font(.caption2)
                .foregroundColor(.secondary)
            }
            .buttonStyle(.plain)

            if !isUser, let regenerate = onRegenerate {
                Button {
                    regenerate()
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 4)
    }
}

// MARK: - Стабилизированный рендер потокового текста без вертикального дрожания

struct StreamingMessageTextView: View {
    let text: String
    let isStreaming: Bool
    let chatStyle: String

    @State private var bufferedText: String = ""
    @State private var lastSyncTime: TimeInterval = 0

    var body: some View {
        Group {
            if isStreaming || chatStyle == "None" {
                Text(bufferedText.isEmpty ? text : bufferedText)
                    .font(.body)
                    .lineSpacing(3)
                    .foregroundColor(.primary)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .transaction { transaction in
                        transaction.animation = nil
                    }
            } else {
                Markdown(text)
                    .markdownTheme(resolvedTheme)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .onAppear {
            bufferedText = text
            lastSyncTime = CACurrentMediaTime()
        }
        .onChange(of: text) { newValue in
            if !isStreaming {
                bufferedText = newValue
                return
            }
            let now = CACurrentMediaTime()
            if now - lastSyncTime >= 0.035 {
                lastSyncTime = now
                var t = Transaction()
                t.disablesAnimations = true
                withTransaction(t) {
                    bufferedText = newValue
                }
            }
        }
        .onChange(of: isStreaming) { streaming in
            if !streaming {
                bufferedText = text
            }
        }
    }

    private var resolvedTheme: Theme {
        switch chatStyle {
        case "GitHub":
            return .gitHub
        case "DocC":
            return .docC
        default:
            return .basic
        }
    }
}
