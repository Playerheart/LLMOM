import SwiftUI

struct ModelSelector: View {

    @Binding var models_previews: [Dictionary<String, String>]
    @Binding var model_file_path: String
    @Binding var model_file_url: URL
    @Binding var model_title: String
    @Binding var toggleSettings: Bool
    @Binding var edit_chat_dialog: Bool

    var import_lable: String
    var download_lable: String
    var selection_lable: String
    var avalible_lable: String

    @State private var isModelImporting: Bool = false

    private var modelSelectorLabel: String {
        if model_file_path.isEmpty ||
           model_file_path == "Select model" ||
           model_file_path == "Select Clip model" ||
           model_file_path == "Add LoRA adapter" {
            return selection_lable
        }
        return model_file_path
    }

    var body: some View {
        HStack {
            Menu {
                Button {
                    Task {
                        isModelImporting = true
                    }
                } label: {
                    Label(import_lable, systemImage: "plus.app")
                }

                if !edit_chat_dialog {
                    Button {
                        Task {
                            toggleSettings = true
                        }
                    } label: {
                        Label(download_lable, systemImage: "icloud.and.arrow.down")
                    }
                }

                Divider()

                Section(avalible_lable) {
                    ForEach(models_previews, id: \.self) { model in
                        if let fileName = model["file_name"] {
                            Button(fileName) {
                                model_file_path = fileName
                                model_title = GetFileNameWithoutExt(fileName: model_file_path)
                                if let resolvedPath = get_path_by_short_name(fileName, dest: "models") {
                                    model_file_url = URL(fileURLWithPath: resolvedPath)
                                } else {
                                    model_file_url = URL(filePath: "/")
                                }
                            }
                        }
                    }
                }
            } label: {
                Label(modelSelectorLabel, systemImage: "ellipsis.circle")
            }
        }
        .fileImporter(
            isPresented: $isModelImporting,
            allowedContentTypes: [.data],
            allowsMultipleSelection: false
        ) { result in
            do {
                guard let selectedFile: URL = try result.get().first else { return }
                let hasAccess = selectedFile.startAccessingSecurityScopedResource()
                defer {
                    if hasAccess {
                        selectedFile.stopAccessingSecurityScopedResource()
                    }
                }

                let copiedName = CopyFileToSandbox(url: selectedFile, dest: "models") ?? selectedFile.lastPathComponent
                model_file_path = copiedName
                if let resolvedPath = get_path_by_short_name(copiedName, dest: "models") {
                    model_file_url = URL(fileURLWithPath: resolvedPath)
                } else {
                    model_file_url = selectedFile
                }
                model_title = GetFileNameWithoutExt(fileName: copiedName)
                models_previews = getFileListByExts(dir: "models", exts: [".gguf", ".bin"]) ?? models_previews
            } catch {
                print("Unable to read file contents: \(error.localizedDescription)")
            }
        }
    }
}
