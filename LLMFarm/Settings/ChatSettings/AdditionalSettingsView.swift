//
//  AdditionalSettingsView.swift
//  LLMFarm
//

import SwiftUI

struct AdditionalSettingsView: View {

    @Binding var save_load_state: Bool
    @Binding var save_as_template_name: String
    @Binding var chat_style: String
    @Binding var chat_styles: [String]

    var get_chat_options_dict: (Bool) -> Dictionary<String, Any>
    var refresh_templates: () -> Void

    @ObservedObject private var diagnostics = InferenceDiagnosticsManager.shared
    @State private var templateSavedIcon: String = "square.and.arrow.down"
    @State private var exportedFileURL: URL? = nil
    @State private var logsClearedToast: Bool = false

    private func chatStyleLabelKey(_ style: String) -> LocalizedStringKey {
        switch style {
        case "None":
            return "additional.chatStyle.none"
        case "DocC":
            return "additional.chatStyle.docc"
        case "Basic":
            return "additional.chatStyle.basic"
        case "GitHub":
            return "additional.chatStyle.github"
        default:
            return LocalizedStringKey(style)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Text("additional.saveAsTemplate")
                SettingInfoButton(
                    titleKey: "additional.saveAsTemplate",
                    descriptionKey: "additional.saveAsTemplate.desc"
                )
                Spacer()
                TextField("additional.newTemplatePlaceholder", text: $save_as_template_name)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 160)

                Button {
                    let options = get_chat_options_dict(true)
                    let fileName = save_as_template_name.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !fileName.isEmpty {
                        _ = CreateChat(options, chat_name: fileName + ".json", save_as_template: true)
                        refresh_templates()
                        templateSavedIcon = "checkmark"
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                            templateSavedIcon = "square.and.arrow.down"
                        }
                    }
                } label: {
                    Image(systemName: templateSavedIcon)
                        .foregroundColor(.accentColor)
                }
                .buttonStyle(.borderless)
            }

            Toggle(isOn: $save_load_state) {
                HStack(spacing: 6) {
                    Text("additional.saveLoadState")
                    SettingInfoButton(
                        titleKey: "additional.saveLoadState",
                        descriptionKey: "additional.saveLoadState.desc"
                    )
                }
            }

            HStack(spacing: 8) {
                Text("additional.chatStyle")
                SettingInfoButton(
                    titleKey: "additional.chatStyle",
                    descriptionKey: "additional.chatStyle.desc"
                )
                Spacer()
                Picker("", selection: $chat_style) {
                    ForEach(chat_styles, id: \.self) { style in
                        Text(chatStyleLabelKey(style)).tag(style)
                    }
                }
            }

            Divider()
                .padding(.vertical, 4)

            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Image(systemName: "waveform.path.ecg")
                        .foregroundColor(.accentColor)
                    Text("Диагностика инференса")
                        .font(.headline)
                    Spacer()
                    Text("\(diagnostics.sessions.count) зап.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color.secondary.opacity(0.14))
                        .clipShape(Capsule())
                }

                Text("Записывает точные параметры движка, шаблон промпта, стоп-токены и поток генерации для выявления причин зацикливания.")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                Toggle(isOn: $diagnostics.autoStopOnLoop) {
                    Text("Авто-остановка при зацикливании")
                        .font(.subheadline)
                }

                if let last = diagnostics.sessions.first {
                    VStack(alignment: .leading, spacing: 6) {
                        HStack {
                            Text("Последний запуск:")
                                .font(.caption)
                                .foregroundColor(.secondary)
                            Spacer()
                            if last.loopDetected {
                                Label("Обнаружен цикл", systemImage: "exclamationmark.triangle.fill")
                                    .font(.caption.bold())
                                    .foregroundColor(.orange)
                            } else {
                                Label("Норма", systemImage: "checkmark.circle.fill")
                                    .font(.caption)
                                    .foregroundColor(.green)
                            }
                        }

                        Text("Модель: \(last.modelName)")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                            .lineLimit(1)

                        HStack(spacing: 5) {
                            Text("Модуль MTP (draft-mtp):")
                                .font(.caption2)
                                .foregroundColor(.secondary)
                            Text(last.mtpActive ? "Активен" : "Неактивен")
                                .font(.caption2.weight(.semibold))
                                .foregroundColor(last.mtpActive ? .green : .secondary)
                            if !last.mtpStatus.isEmpty {
                                Text("(\(last.mtpStatus))")
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                                    .lineLimit(1)
                            }
                        }

                        Text("Токенов: \(last.totalTokens) • \(String(format: "%.1f", last.tokensPerSec)) ток/с • Стоп: \(last.stopReason)")
                            .font(.caption2)
                            .foregroundColor(.secondary)

                        if last.loopDetected && !last.loopPattern.isEmpty {
                            Text("Паттерн цикла: «\(last.loopPattern)»")
                                .font(.caption2)
                                .foregroundColor(.orange)
                                .lineLimit(2)
                        }
                    }
                    .padding(10)
                    .background(Color.secondary.opacity(0.1))
                    .cornerRadius(10)
                }

                HStack(spacing: 10) {
                    if let url = exportedFileURL ?? diagnostics.exportReportFileURL() {
                        ShareLink(item: url) {
                            HStack(spacing: 6) {
                                Image(systemName: "square.and.arrow.up")
                                Text("Сохранить лог (.json)")
                            }
                            .font(.subheadline.weight(.medium))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 9)
                            .background(Color.accentColor.opacity(0.16))
                            .foregroundColor(.accentColor)
                            .cornerRadius(10)
                        }
                        .simultaneousGesture(TapGesture().onEnded {
                            exportedFileURL = diagnostics.exportReportFileURL()
                        })
                    } else {
                        Button {
                            exportedFileURL = diagnostics.exportReportFileURL()
                        } label: {
                            HStack(spacing: 6) {
                                Image(systemName: "doc.text")
                                Text("Нет записей")
                            }
                            .font(.subheadline)
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 9)
                            .background(Color.secondary.opacity(0.12))
                            .foregroundColor(.secondary)
                            .cornerRadius(10)
                        }
                        .disabled(true)
                    }

                    Button(role: .destructive) {
                        diagnostics.clearLogs()
                        exportedFileURL = nil
                        logsClearedToast = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                            logsClearedToast = false
                        }
                    } label: {
                        Image(systemName: logsClearedToast ? "checkmark" : "trash")
                            .padding(.vertical, 9)
                            .padding(.horizontal, 14)
                            .background(Color.red.opacity(0.12))
                            .foregroundColor(.red)
                            .cornerRadius(10)
                    }
                    .buttonStyle(.plain)
                    .disabled(diagnostics.sessions.isEmpty)
                }
            }
        }
        .padding(.vertical, 4)
        .onAppear {
            exportedFileURL = diagnostics.exportReportFileURL()
        }
    }
}
