//
//  SettingsView.swift
//  LLMFarm
//

import SwiftUI

struct SettingsView: View {
    @EnvironmentObject var fineTuneModel: FineTuneModel
    @Binding var current_detail_view_name: String?
    @State var settings_menu_items = [
        ["icon": "square.stack.3d.up.fill", "value": "Models", "name": "Models"],
    ]
    @State var tabIndex: Int

    init(current_detail_view_name: Binding<String?>, initialTabIndex: Int = 0) {
        self._current_detail_view_name = current_detail_view_name
        self._tabIndex = State(initialValue: initialTabIndex)
    }

    var body: some View {
        HStack(spacing: 0) {
            AppSettingTabs(index: $tabIndex)

            GeometryReader { _ in
                VStack {
                    HStack {
                        Text("appSettings.title")
                            .fontWeight(.semibold)
                            .font(.title2)
                    }
                    .padding([.leading, .trailing], 2)

                    switch tabIndex {
                    case 0:
                        ModelsView("models")
                    case 1:
                        DownloadModelsView()
                    case 2:
                        About()
                    default:
                        ModelsView("models")
                    }
                }
#if os(macOS)
                .padding(.top, topSafeAreaInset())
                .padding(.bottom, bottomSafeAreaInset())
#else
                .padding(.top, UIApplication.shared.keyWindow?.safeAreaInsets.top)
                .padding(.bottom, UIApplication.shared.keyWindow?.safeAreaInsets.bottom)
#endif
                .padding([.leading, .trailing], 1)
            }
        }
        .edgesIgnoringSafeArea(.all)
    }
}
