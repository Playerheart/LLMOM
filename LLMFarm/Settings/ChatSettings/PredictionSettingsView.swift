//
//  LLMFarm/Settings/ChatSettings/PredictionSettingsView.swift
//  LLMFarm
//

import SwiftUI

struct SettingInfoButton: View {
    let titleKey: LocalizedStringKey
    let descriptionKey: LocalizedStringKey
    @State private var isPresented = false

    var body: some View {
        Button {
            isPresented.toggle()
        } label: {
            Image(systemName: "info.circle")
                .font(.subheadline)
                .foregroundColor(.accentColor)
        }
        .buttonStyle(.borderless)
        .popover(isPresented: $isPresented) {
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    Text(titleKey)
                        .font(.headline)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(descriptionKey)
                        .font(.footnote)
                        .foregroundColor(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(16)
                .frame(minWidth: 260, idealWidth: 300, maxWidth: 330, alignment: .leading)
            }
            .frame(maxHeight: 280)
            .fixedSize(horizontal: false, vertical: true)
            .presentationCompactAdaptation(.popover)
        }
    }
}

struct NumericPresetOption<T: Hashable>: Identifiable {
    let id = UUID()
    let value: T
    let title: LocalizedStringKey
}

struct NumericPresetSelector<T: Hashable & LosslessStringConvertible>: View {
    @Binding var value: T
    let options: [NumericPresetOption<T>]
    @State private var isManualEditing = false
    @State private var manualText = ""

    var body: some View {
        if isManualEditing {
            HStack(spacing: 6) {
                TextField("", text: $manualText)
                    #if os(iOS)
                    .keyboardType(.numberPad)
                    #endif
                    .frame(width: 72)
                    .multilineTextAlignment(.trailing)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit {
                        commitManual()
                    }
                Button {
                    commitManual()
                } label: {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundColor(.accentColor)
                }
                .buttonStyle(.borderless)
            }
        } else {
            Menu {
                ForEach(options) { option in
                    Button {
                        value = option.value
                    } label: {
                        if option.value == value {
                            Label(option.title, systemImage: "checkmark")
                        } else {
                            Text(option.title)
                        }
                    }
                }
                Divider()
                Button {
                    manualText = String(value)
                    isManualEditing = true
                } label: {
                    Label("preset.customManual", systemImage: "pencil")
                }
            } label: {
                HStack(spacing: 4) {
                    Text(String(value))
                        .monospacedDigit()
                        .foregroundColor(.primary)
                    Image(systemName: "chevron.up.chevron.down")
                        .font(.caption2)
                        .foregroundColor(.accentColor)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color.secondary.opacity(0.16))
                .cornerRadius(8)
            }
        }
    }

    private func commitManual() {
        let trimmed = manualText.trimmingCharacters(in: .whitespacesAndNewlines)
        if let parsed = T(trimmed) {
            value = parsed
        }
        isManualEditing = false
    }
}

struct PredictionSettingsView: View {

    @Binding var model_context: Int32
    @Binding var model_n_batch: Int32
    @Binding var n_predict: Int32
    @Binding var numberOfThreads: Int32
    @Binding var use_metal: Bool
    @Binding var use_clip_metal: Bool
    @Binding var mlock: Bool
    @Binding var mmap: Bool
    @Binding var flash_attn: Bool
    @Binding var kv_cache_type: String
    @Binding var model_inference: String
    @Binding var model_inference_inner: String
    @Binding var has_clip: Bool

    private let kvCacheTypes = ["F16", "Q8_0", "Q4_0"]

    private let threadPresets: [NumericPresetOption<Int32>] = [
        NumericPresetOption(value: 0, title: "preset.threads.auto"),
        NumericPresetOption(value: 4, title: "preset.threads.4"),
        NumericPresetOption(value: 6, title: "preset.threads.6"),
        NumericPresetOption(value: 8, title: "preset.threads.8")
    ]

    private let contextPresets: [NumericPresetOption<Int32>] = [
        NumericPresetOption(value: 2048, title: "preset.context.2048"),
        NumericPresetOption(value: 4096, title: "preset.context.4096"),
        NumericPresetOption(value: 8192, title: "preset.context.8192"),
        NumericPresetOption(value: 16384, title: "preset.context.16384")
    ]

    private let batchPresets: [NumericPresetOption<Int32>] = [
        NumericPresetOption(value: 256, title: "preset.batch.256"),
        NumericPresetOption(value: 512, title: "preset.batch.512"),
        NumericPresetOption(value: 1024, title: "preset.batch.1024")
    ]

    private let predictPresets: [NumericPresetOption<Int32>] = [
        NumericPresetOption(value: 0, title: "preset.predict.unlimited"),
        NumericPresetOption(value: 512, title: "preset.predict.512"),
        NumericPresetOption(value: 1024, title: "preset.predict.1024"),
        NumericPresetOption(value: 2048, title: "preset.predict.2048")
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Text("prediction.threads")
                    .fixedSize(horizontal: false, vertical: true)
                SettingInfoButton(titleKey: "prediction.threads", descriptionKey: "prediction.threads.desc")
                Spacer(minLength: 8)
                NumericPresetSelector(value: $numberOfThreads, options: threadPresets)
            }

            HStack(spacing: 8) {
                Text("prediction.context")
                    .fixedSize(horizontal: false, vertical: true)
                SettingInfoButton(titleKey: "prediction.context", descriptionKey: "prediction.context.desc")
                Spacer(minLength: 8)
                NumericPresetSelector(value: $model_context, options: contextPresets)
            }

            HStack(spacing: 8) {
                Text("prediction.batchSize")
                    .fixedSize(horizontal: false, vertical: true)
                SettingInfoButton(titleKey: "prediction.batchSize", descriptionKey: "prediction.batchSize.desc")
                Spacer(minLength: 8)
                NumericPresetSelector(value: $model_n_batch, options: batchPresets)
            }

            HStack(spacing: 8) {
                Text("prediction.predictCount")
                    .fixedSize(horizontal: false, vertical: true)
                SettingInfoButton(titleKey: "prediction.predictCount", descriptionKey: "prediction.predictCount.desc")
                Spacer(minLength: 8)
                NumericPresetSelector(value: $n_predict, options: predictPresets)
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("prediction.kvCache")
                    SettingInfoButton(titleKey: "prediction.kvCache", descriptionKey: "prediction.kvCache.desc")
                }
                Picker("", selection: $kv_cache_type) {
                    ForEach(kvCacheTypes, id: \.self) { type in
                        Text(type).tag(type)
                    }
                }
                .pickerStyle(.segmented)
            }

            Divider()

            Toggle(isOn: $use_metal) {
                HStack(spacing: 6) {
                    Text("prediction.metal")
                    SettingInfoButton(titleKey: "prediction.metal", descriptionKey: "prediction.metal.desc")
                }
            }

            if has_clip {
                Toggle(isOn: $use_clip_metal) {
                    HStack(spacing: 6) {
                        Text("prediction.clipMetal")
                        SettingInfoButton(titleKey: "prediction.clipMetal", descriptionKey: "prediction.clipMetal.desc")
                    }
                }
            }

            Toggle(isOn: $flash_attn) {
                HStack(spacing: 6) {
                    Text("prediction.flashAttn")
                    SettingInfoButton(titleKey: "prediction.flashAttn", descriptionKey: "prediction.flashAttn.desc")
                }
            }

            Toggle(isOn: $mmap) {
                HStack(spacing: 6) {
                    Text("prediction.mmap")
                    SettingInfoButton(titleKey: "prediction.mmap", descriptionKey: "prediction.mmap.desc")
                }
            }

            #if !os(iOS)
            Toggle(isOn: $mlock) {
                HStack(spacing: 6) {
                    Text("prediction.mlock")
                    SettingInfoButton(titleKey: "prediction.mlock", descriptionKey: "prediction.mlock.desc")
                }
            }
            #endif
        }
        .padding(6)
    }
}
