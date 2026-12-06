//
//  LLMFarm/Settings/ChatSettings/BasicSettingsView.swift
//  LLMFarm
//

import SwiftUI

struct BasicSettingsView: View {

    @Binding var chat_title: String
    @Binding var model_icon: String
    @Binding var model_icons: [String]
    @Binding var model_inferences: [String]
    @Binding var ggjt_v3_inferences: [String]
    @Binding var model_inference: String
    @Binding var ggjt_v3_inference: String
    @Binding var model_inference_inner: String
    @Binding var model_settings_template: ChatSettingsTemplate
    @Binding var model_setting_templates: [ChatSettingsTemplate]
    @Binding var applying_template: Bool
    var apply_setting_template: (ChatSettingsTemplate) -> Void

    private let symbolIcons: [(symbol: String, titleKey: LocalizedStringKey)] = [
        ("bubble.left.and.bubble.right.fill", "icon.name.chat"),
        ("cpu.fill", "icon.name.processor"),
        ("sparkles", "icon.name.ai"),
        ("doc.text.magnifyingglass", "icon.name.documents"),
        ("chevron.left.forwardslash.chevron.right", "icon.name.code"),
        ("brain.head.profile", "icon.name.brain"),
        ("waveform", "icon.name.voice"),
        ("lightbulb.fill", "icon.name.idea")
    ]

    private var currentSymbol: String {
        let legacyMap: [String: String] = [
            "ava0": "bubble.left.and.bubble.right.fill",
            "ava1": "cpu.fill",
            "ava2": "sparkles",
            "ava3": "doc.text.magnifyingglass",
            "ava4": "chevron.left.forwardslash.chevron.right",
            "ava5": "brain.head.profile",
            "ava6": "waveform",
            "ava7": "lightbulb.fill"
        ]
        if let mapped = legacyMap[model_icon] {
            return mapped
        }
        return symbolIcons.contains(where: { $0.symbol == model_icon }) ? model_icon : "bubble.left.and.bubble.right.fill"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 12) {
                Menu {
                    ForEach(symbolIcons, id: \.symbol) { item in
                        Button {
                            model_icon = item.symbol
                        } label: {
                            Label(item.titleKey, systemImage: item.symbol)
                        }
                    }
                } label: {
                    ZStack {
                        Circle()
                            .fill(Color.accentColor.opacity(0.15))
                            .frame(width: 44, height: 44)
                        Image(systemName: currentSymbol)
                            .font(.system(size: 18, weight: .semibold))
                            .foregroundColor(.accentColor)
                    }
                }

                #if os(macOS)
                DidEndEditingTextField(text: $chat_title, didEndEditing: { _ in })
                    .frame(maxWidth: .infinity, alignment: .leading)
                #else
                TextField("basicSettings.title.placeholder", text: $chat_title)
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: .infinity, alignment: .leading)
                #endif
            }
            .padding(.top, 4)

            HStack {
                Text("basicSettings.autoPresetStatus")
                    .font(.caption)
                    .foregroundColor(.secondary)
                Spacer()
                Text(model_settings_template.template_name)
                    .font(.caption.weight(.medium))
                    .foregroundColor(.accentColor)
            }
            .padding(.horizontal, 4)
        }
    }
}
