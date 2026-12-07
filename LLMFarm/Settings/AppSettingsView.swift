//
//  SettingsView.swift
//  LLMFarm
//

import SwiftUI

struct SettingsView: View {
    @EnvironmentObject var fineTuneModel: FineTuneModel
    @Environment(\.dismiss) private var dismiss
    @Binding var current_detail_view_name: String?
    @State var settings_menu_items = [
        ["icon": "square.stack.3d.up.fill", "value": "Models", "name": "Models"],
    ]
    @State var tabIndex: Int

    init(current_detail_view_name: Binding<String?>, initialTabIndex: Int = 0) {
        self._current_detail_view_name = current_detail_view_name
        self._tabIndex = State(initialValue: initialTabIndex)
    }

    private var sectionTitleKey: LocalizedStringKey {
        switch tabIndex {
        case 0: return "appSettings.tab.models"
        case 1: return "appSettings.tab.download"
        case 2: return "appSettings.tab.info"
        default: return "appSettings.title"
        }
    }

    var body: some View {
        VStack(spacing: 8) {
            HStack {
                Text(sectionTitleKey)
                    .font(.headline)
                Spacer()
                Button("common.done") {
                    dismiss()
                }
                .fontWeight(.semibold)
            }
            .padding(.horizontal, 16)
            .padding(.top, 14)

            AppSettingTabs(index: $tabIndex)

            TabView(selection: $tabIndex) {
                GroupBox {
                    ModelsView("models")
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .padding(.horizontal, 12)
                .padding(.bottom, 12)
                .tag(0)

                GroupBox {
                    DownloadModelsView()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .padding(.horizontal, 12)
                .padding(.bottom, 12)
                .tag(1)

                GroupBox {
                    About()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                .padding(.horizontal, 12)
                .padding(.bottom, 12)
                .tag(2)
            }
            #if os(iOS)
            .tabViewStyle(.page(indexDisplayMode: .never))
            #endif
        }
        .background(Color(UIColor.systemGroupedBackground).ignoresSafeArea())
    }
}
