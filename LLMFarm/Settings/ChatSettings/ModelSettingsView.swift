//
//  ModelSettings.swift
//  LLMFarm
//

import SwiftUI

struct ModelSettingsView: View {
    @Binding var model_file_url: URL
    @Binding var model_file_path: String
    @Binding var model_title: String
    
    @Binding var clip_model_file_url: URL
    @Binding var clip_model_file_path: String
    @Binding var clip_model_title: String
    
    @Binding var lora_file_url: URL
    @Binding var lora_file_path: String
    @Binding var lora_title: String
    @Binding var lora_file_scale: Float
    @Binding var add_chat_dialog: Bool
    @Binding var edit_chat_dialog: Bool
    @Binding var toggleSettings: Bool
    
    @Binding var models_previews: [Dictionary<String, String>]
    @Binding var loras_previews: [Dictionary<String, String>]
    
    @Binding var has_lora: Bool
    @Binding var has_clip: Bool
    
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ModelSelector(
                models_previews: $models_previews,
                model_file_path: $model_file_path,
                model_file_url: $model_file_url,
                model_title: $model_title,
                toggleSettings: $toggleSettings,
                edit_chat_dialog: $edit_chat_dialog,
                import_lable: NSLocalizedString("modelSettings.importFromFile", comment: ""),
                download_lable: NSLocalizedString("modelSettings.downloadModels", comment: ""),
                selection_lable: NSLocalizedString("modelSettings.selectModel", comment: ""),
                avalible_lable: NSLocalizedString("modelSettings.availableModels", comment: "")
            )
            .padding(.top, 8)
            .padding(.horizontal, 5)

            if has_clip {
                ModelSelector(
                    models_previews: $models_previews,
                    model_file_path: $clip_model_file_path,
                    model_file_url: $clip_model_file_url,
                    model_title: $clip_model_title,
                    toggleSettings: $toggleSettings,
                    edit_chat_dialog: $edit_chat_dialog,
                    import_lable: NSLocalizedString("modelSettings.importFromFile", comment: ""),
                    download_lable: NSLocalizedString("modelSettings.downloadModels", comment: ""),
                    selection_lable: NSLocalizedString("modelSettings.selectClipModel", comment: ""),
                    avalible_lable: NSLocalizedString("modelSettings.availableModels", comment: "")
                )
                .padding(.top, 4)
                .padding(.horizontal, 5)
            }

            if has_lora {
                HStack {
                    ModelSelector(
                        models_previews: $loras_previews,
                        model_file_path: $lora_file_path,
                        model_file_url: $lora_file_url,
                        model_title: $lora_title,
                        toggleSettings: $toggleSettings,
                        edit_chat_dialog: $edit_chat_dialog,
                        import_lable: NSLocalizedString("modelSettings.importFromFile", comment: ""),
                        download_lable: NSLocalizedString("modelSettings.downloadModels", comment: ""),
                        selection_lable: NSLocalizedString("modelSettings.selectAdapter", comment: ""),
                        avalible_lable: NSLocalizedString("modelSettings.availableAdapters", comment: "")
                    )
                    .padding(.leading, 5)

                    Spacer()

                    TextField("modelSettings.scalePlaceholder", value: $lora_file_scale, format: .number)
                        .frame(maxWidth: 50, alignment: .leading)
                        .multilineTextAlignment(.trailing)
                        .textFieldStyle(.plain)
                        .padding(.trailing, 5)
#if os(iOS)
                        .keyboardType(.numbersAndPunctuation)
#endif
                }
            }

            Toggle(isOn: $has_clip) {
                HStack(spacing: 6) {
                    Text("modelSettings.clipToggle")
                        .lineLimit(1)
                        .fixedSize(horizontal: true, vertical: false)
                    SettingInfoButton(
                        titleKey: "modelSettings.clipToggle",
                        descriptionKey: "modelSettings.clipToggle.desc"
                    )
                }
            }
            .padding(.top, 4)
            .padding(.horizontal, 5)
            .padding(.bottom, 6)
        }
    }
}
