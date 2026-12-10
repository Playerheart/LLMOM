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

    private static let timeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "HH:mm:ss"
        return df
    }()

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
                    Text("Диагностика инференса и ошибок")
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
                .id("diagnostics_log_section")

                Text("Записывает ошибки загрузки, сбои движка llama.cpp, параметры генерации, статус MTP и поток токенов для анализа.")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                Toggle(isOn: $diagnostics.autoStopOnLoop) {
                    Text("Авто-остановка при зацикливании")
                        .font(.subheadline)
                }

                if diagnostics.sessions.isEmpty {
                    Text("Журнал пуст. Все ошибки запуска моделей и детали генерации будут автоматически появляться здесь.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.secondary.opacity(0.08))
                        .cornerRadius(10)
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(diagnostics.sessions.prefix(8)) { entry in
                            VStack(alignment: .leading, spacing: 5) {
                                HStack {
                                    Text(Self.timeFormatter.string(from: entry.timestamp))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundColor(.secondary)
                                    Spacer()
                                    if entry.isError {
                                        Label("Ошибка", systemImage: "xmark.octagon.fill")
                                            .font(.caption.bold())
                                            .foregroundColor(.red)
                                    } else if entry.loopDetected {
                                        Label("Обнаружен цикл", systemImage: "exclamationmark.triangle.fill")
                                            .font(.caption.bold())
                                            .foregroundColor(.orange)
                                    } else {
                                        Label("Норма", systemImage: "checkmark.circle.fill")
                                            .font(.caption)
                                            .foregroundColor(.green)
                                    }
                                }

                                Text("Модель: \(entry.modelName)")
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                                    .lineLimit(1)

                                if entry.isError {
                                    Text(entry.errorMessage.isEmpty ? entry.stopReason : entry.errorMessage)
                                        .font(.caption)
                                        .foregroundColor(.red)
                                        .fixedSize(horizontal: false, vertical: true)
                                        .textSelection(.enabled)
                                } else {
                                    HStack(spacing: 5) {
                                        Text("Модуль MTP (draft-mtp):")
                                            .font(.caption2)
                                            .foregroundColor(.secondary)
                                        Text(entry.mtpActive ? "Активен" : "Неактивен")
                                            .font(.caption2.weight(.semibold))
                                            .foregroundColor(entry.mtpActive ? .green : .secondary)
                                        if !entry.mtpStatus.isEmpty {
                                            Text("(\(entry.mtpStatus))")
                                                .font(.caption2)
                                                .foregroundColor(.secondary)
                                                .lineLimit(1)
                                        }
                                    }

                                    Text("Токенов: \(entry.totalTokens) • \(String(format: "%.1f", entry.tokensPerSec)) ток/с • Стоп: \(entry.stopReason)")
                                        .font(.caption2)
                                        .foregroundColor(.secondary)

                                    if entry.loopDetected && !entry.loopPattern.isEmpty {
                                        Text("Паттерн цикла: «\(entry.loopPattern)»")
                                            .font(.caption2)
                                            .foregroundColor(.orange)
                                            .lineLimit(2)
                                    }
                                }
                            }
                            .padding(10)
                            .background(entry.isError ? Color.red.opacity(0.09) : Color.secondary.opacity(0.1))
                            .overlay(
                                RoundedRectangle(cornerRadius: 10)
                                    .stroke(entry.isError ? Color.red.opacity(0.35) : Color.clear, lineWidth: 1)
                            )
                            .cornerRadius(10)
                        }
                    }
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
