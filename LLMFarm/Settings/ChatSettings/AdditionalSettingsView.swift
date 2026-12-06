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

    @State private var templateSavedIcon: String = "square.and.arrow.down"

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
        VStack(alignment: .leading, spacing: 12) {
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
        }
        .padding(.vertical, 4)
    }
}
