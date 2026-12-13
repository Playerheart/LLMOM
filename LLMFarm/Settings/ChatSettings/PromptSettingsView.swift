//
//  LLMFarm/Settings/ChatSettings/PromptSettingsView.swift
//  LLMFarm
//

import SwiftUI

struct PromptSettingsView: View {

    @Binding var prompt_format: String
    @Binding var warm_prompt: String
    @Binding var skip_tokens: String
    @Binding var reverse_prompt: String
    @Binding var add_bos_token: Bool
    @Binding var add_eos_token: Bool
    @Binding var parse_special_tokens: Bool
    @Binding var auto_chat_template: Bool
    @Binding var model_inference: String

    @State private var showManualFormat: Bool = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                GroupBox(label: Text("promptSettings.autoTemplate.title")) {
                    Toggle(isOn: $auto_chat_template) {
                        HStack(spacing: 6) {
                            Text("promptSettings.autoTemplate.toggle")
                            SettingInfoButton(
                                titleKey: "promptSettings.autoTemplate.title",
                                descriptionKey: "promptSettings.autoTemplate.desc"
                            )
                        }
                    }
                    .onChange(of: auto_chat_template) { enabled in
                        if enabled {
                            // Сбрасываем ручной шаблон, чтобы sanitizeChatConfig не откатывал auto_chat_template обратно в false
                            prompt_format = "{{prompt}}"
                            withAnimation {
                                showManualFormat = false
                            }
                        } else {
                            withAnimation {
                                showManualFormat = true
                            }
                        }
                    }
                    .padding(6)
                }

                GroupBox(label: Text("promptSettings.section.format")) {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack(spacing: 6) {
                            Text("promptSettings.section.format")
                                .font(.subheadline)
                            SettingInfoButton(
                                titleKey: "promptSettings.section.format",
                                descriptionKey: "promptSettings.section.format.desc"
                            )
                            Spacer()
                        }

                        if !auto_chat_template || showManualFormat {
                            TextEditor(text: $prompt_format)
                                .frame(minHeight: 100)
                                .font(.system(.footnote, design: .monospaced))
                                .padding(4)
                                .background(
                                    RoundedRectangle(cornerRadius: 8)
                                        .stroke(Color.secondary.opacity(0.25), lineWidth: 1)
                                )
                                .onChange(of: prompt_format) { newValue in
                                    let trimmed = newValue.trimmingCharacters(in: .whitespacesAndNewlines)
                                    if !trimmed.isEmpty && trimmed != "{{prompt}}" && auto_chat_template {
                                        auto_chat_template = false
                                    }
                                }
                        } else {
                            Button {
                                auto_chat_template = false
                                withAnimation {
                                    showManualFormat = true
                                }
                            } label: {
                                HStack {
                                    Text("Редактировать шаблон вручную")
                                        .font(.caption)
                                        .foregroundColor(.accentColor)
                                    Spacer()
                                    Image(systemName: "chevron.down")
                                        .font(.caption)
                                        .foregroundColor(.secondary)
                                }
                                .padding(.vertical, 4)
                            }
                            .buttonStyle(.borderless)
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 6) {
                                Text("promptSettings.reversePrompts")
                                SettingInfoButton(
                                    titleKey: "promptSettings.reversePrompts",
                                    descriptionKey: "promptSettings.reversePrompts.desc"
                                )
                            }
                            TextField("<|im_end|>", text: $reverse_prompt)
                                .textFieldStyle(.roundedBorder)
                                .font(.system(.footnote, design: .monospaced))
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 6) {
                                Text("promptSettings.skipTokens")
                                SettingInfoButton(
                                    titleKey: "promptSettings.skipTokens",
                                    descriptionKey: "promptSettings.skipTokens.desc"
                                )
                            }
                            TextField("<|im_start|>", text: $skip_tokens)
                                .textFieldStyle(.roundedBorder)
                                .font(.system(.footnote, design: .monospaced))
                        }
                    }
                    .padding(6)
                }

                GroupBox(label: Text("promptSettings.section.options")) {
                    VStack(alignment: .leading, spacing: 10) {
                        Toggle(isOn: $add_bos_token) {
                            HStack(spacing: 6) {
                                Text("promptSettings.bos")
                                SettingInfoButton(titleKey: "promptSettings.bos", descriptionKey: "promptSettings.bos.desc")
                            }
                        }
                        Toggle(isOn: $add_eos_token) {
                            HStack(spacing: 6) {
                                Text("promptSettings.eos")
                                SettingInfoButton(titleKey: "promptSettings.eos", descriptionKey: "promptSettings.eos.desc")
                            }
                        }
                        Toggle(isOn: $parse_special_tokens) {
                            HStack(spacing: 6) {
                                Text("promptSettings.parseSpecial")
                                SettingInfoButton(titleKey: "promptSettings.parseSpecial", descriptionKey: "promptSettings.parseSpecial.desc")
                            }
                        }
                    }
                    .padding(6)
                }
            }
            .padding(.bottom, 12)
        }
        .scrollDismissesKeyboard(.interactively)
        .onAppear {
            let trimmed = prompt_format.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "{{prompt}}" {
                showManualFormat = true
            }
        }
    }
}
