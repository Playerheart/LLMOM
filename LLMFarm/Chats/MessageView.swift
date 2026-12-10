//
//  MessageView.swift
//  LLMFarm
//

import SwiftUI
import MarkdownUI

struct MessageView: View {
    @EnvironmentObject var aiChatModel: AIChatModel
    @ObservedObject private var voiceManager = VoiceAssistantManager.shared

    var message: Message
    @Binding var chat_style: String
    var status: String?

    @State private var isExpanded: Bool = false
    @State private var copiedAll: Bool = false

    private var cleanDisplayText: String {
        var text = message.text
        if let openRange = text.range(of: "<think>"),
           let closeRange = text.range(of: "</think>"),
           openRange.lowerBound < closeRange.upperBound {
            text.removeSubrange(openRange.lowerBound..<closeRange.upperBound)
        } else if let openRange = text.range(of: "<think>") {
            text = String(text[..<openRange.lowerBound])
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var isErrorMessage: Bool {
        if case .error = message.state {
            return true
        }
        let lower = cleanDisplayText.lowercased()
        return lower.hasPrefix("load model error") ||
               lower.hasPrefix("failed to initialize") ||
               lower.hasPrefix("model context is unavailable") ||
               lower.hasPrefix("недостаточно оперативной памяти")
    }

    private var isSpeakingThisMessage: Bool {
        voiceManager.isSpeaking && voiceManager.speakingMessageID == message.id
    }

    private func get_chat_style(_ style: String) -> Theme {
        switch style {
        case "DocC":
            return .docC
        case "GitHub":
            return .gitHub
        default:
            return .basic
        }
    }

    var body: some View {
        HStack(alignment: .bottom, spacing: 8) {
            if message.sender == .user {
                Spacer(minLength: 36)
            }

            VStack(alignment: message.sender == .user ? .trailing : .leading, spacing: 4) {
                if message.sender == .system {
                    HStack(spacing: 6) {
                        Text(message.header.isEmpty ? "AI" : message.header)
                            .font(.caption2.weight(.semibold))
                            .foregroundColor(isErrorMessage ? .red : .secondary)

                        if isErrorMessage {
                            Text("• Нажмите, чтобы открыть лог")
                                .font(.caption2)
                                .foregroundColor(.red.opacity(0.85))
                        }
                    }
                    .padding(.leading, 4)
                }

                if let attachment = message.attachment, message.attachment_type == "img",
                   let imgPath = get_path_by_short_name(attachment, dest: "cache/images"),
                   let uiImg = UIImage(contentsOfFile: imgPath) {
                    Image(uiImage: uiImg)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: 240, maxHeight: 240)
                        .cornerRadius(14)
                }

                if isErrorMessage {
                    Button {
                        aiChatModel.requestOpenDiagnosticsLog()
                    } label: {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 6) {
                                Image(systemName: "exclamationmark.octagon.fill")
                                    .foregroundColor(.red)
                                Text("Ошибка запуска или генерации")
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundColor(.red)
                                Spacer()
                                Image(systemName: "arrow.up.right.square")
                                    .font(.caption)
                                    .foregroundColor(.red.opacity(0.85))
                            }

                            Text(cleanDisplayText.isEmpty ? "Неизвестная ошибка движка" : cleanDisplayText)
                                .font(.footnote)
                                .foregroundColor(.primary)
                                .multilineTextAlignment(.leading)
                                .fixedSize(horizontal: false, vertical: true)

                            HStack(spacing: 4) {
                                Text("Открыть журнал в «Продвинутые настройки → Прочее»")
                                    .font(.caption2.weight(.medium))
                                    .foregroundColor(.red)
                                Image(systemName: "chevron.right")
                                    .font(.caption2)
                                    .foregroundColor(.red)
                            }
                            .padding(.top, 2)
                        }
                        .padding(.horizontal, 13)
                        .padding(.vertical, 10)
                        .background(Color.red.opacity(0.11))
                        .overlay(
                            RoundedRectangle(cornerRadius: 16, style: .continuous)
                                .stroke(Color.red.opacity(0.45), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    }
                    .buttonStyle(.plain)
                } else {
                    VStack(alignment: .leading, spacing: 6) {
                        if cleanDisplayText.isEmpty {
                            if case .predicting = message.state {
                                HStack(spacing: 6) {
                                    ThreeDots()
                                    if aiChatModel.isThinking {
                                        Text("chat.status.thinking")
                                            .font(.caption)
                                            .foregroundColor(.secondary)
                                    }
                                }
                                .padding(.vertical, 4)
                            } else if case .none = message.state {
                                ThreeDots()
                                    .padding(.vertical, 4)
                            }
                        } else if chat_style == "None" || message.sender == .user {
                            Text(cleanDisplayText)
                                .font(.body)
                                .foregroundColor(message.sender == .user ? .white : .primary)
                                .textSelection(.enabled)
                        } else {
                            Markdown(cleanDisplayText)
                                .markdownTheme(get_chat_style(chat_style))
                                .textSelection(.enabled)
                        }
                    }
                    .padding(.horizontal, 13)
                    .padding(.vertical, 9)
                    .background(
                        message.sender == .user
                            ? Color.accentColor
                            : Color.secondary.opacity(0.13)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                }

                if message.sender == .system, !cleanDisplayText.isEmpty {
                    HStack(spacing: 12) {
                        if case .predicted(let totalSecond) = message.state {
                            if message.tokens_count > 0 {
                                Text(String(format: NSLocalizedString("message.stats.tokensTimeSpeed", comment: ""), message.tokens_count, totalSecond, message.tok_sec))
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                                    .monospacedDigit()
                            } else {
                                Text(String(format: NSLocalizedString("message.stats.timeAndSpeed", comment: ""), totalSecond, message.tok_sec))
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                                    .monospacedDigit()
                            }
                        }

                        Button {
                            #if os(iOS)
                            UIPasteboard.general.string = cleanDisplayText
                            #elseif os(macOS)
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(cleanDisplayText, forType: .string)
                            #endif
                            copiedAll = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                                copiedAll = false
                            }
                        } label: {
                            Label(
                                copiedAll ? "message.copied.all" : "message.copy.all",
                                systemImage: copiedAll ? "checkmark" : "doc.on.doc"
                            )
                            .font(.caption2)
                            .foregroundColor(.secondary)
                        }
                        .buttonStyle(.borderless)

                        Button {
                            if isSpeakingThisMessage {
                                voiceManager.stopSpeaking()
                            } else {
                                voiceManager.speak(text: cleanDisplayText, messageID: message.id)
                            }
                        } label: {
                            Label(
                                isSpeakingThisMessage ? "message.voice.stop" : "message.voice.speak",
                                systemImage: isSpeakingThisMessage ? "stop.circle.fill" : "speaker.wave.2"
                            )
                            .font(.caption2)
                            .foregroundColor(isSpeakingThisMessage ? .accentColor : .secondary)
                        }
                        .buttonStyle(.borderless)
                    }
                    .padding(.leading, 4)
                }
            }

            if message.sender == .system {
                Spacer(minLength: 24)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 3)
    }
}
