import SwiftUI

/// Экран настройки и быстрого управления умным домом (открывается по нажатию на «домик» в списке чатов)
struct SmartHomeDashboardView: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject var aiChatModel: AIChatModel

    // Сохраняемые настройки Home Assistant (Пункт 1)
    @AppStorage("ha_server_url") private var haServerURL: String = "http://192.168.1.100:8123"
    @AppStorage("ha_long_lived_token") private var haToken: String = ""
    @AppStorage("ha_enabled") private var haEnabled: Bool = false

    // Включение прямого Wi-Fi / Shortcuts (Пункт 2) и Apple HomeKit (Пункт 3)
    @AppStorage("wifi_direct_enabled") private var wifiDirectEnabled: Bool = true
    @AppStorage("homekit_enabled") private var homeKitEnabled: Bool = false

    @State private var devices: [SmartDevice] = []
    @State private var isSyncing: Bool = false
    @State private var statusMessage: String = ""
    @State private var showAddWiFiDeviceSheet: Bool = false

    // Локальный реестр пользовательских Wi-Fi / Shortcuts устройств
    @State private var wifiDevices: [CustomWiFiDeviceConfig] = []

    var body: some View {
        NavigationStack {
            List {
                // Секция 1: Подключение к серверу Home Assistant
                Section {
                    Toggle("Сервер Home Assistant", isOn: $haEnabled)
                    if haEnabled {
                        TextField("URL (напр. http://192.168.1.100:8123)", text: $haServerURL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .keyboardType(.URL)
                        SecureField("Long-Lived Access Token", text: $haToken)
                    }
                } header: {
                    Label("1. Home Assistant (Сервер)", systemImage: "server.rack")
                } footer: {
                    Text("Подключает все Wi-Fi устройства (Tuya, Xiaomi, Sonoff, Zigbee), привязанные к вашему серверу HA.")
                }

                // Секция 2: Прямые Wi-Fi HTTP устройства и Apple Shortcuts (без сервера)
                Section {
                    Toggle("Wi-Fi HTTP и Быстрые команды", isOn: $wifiDirectEnabled)
                    if wifiDirectEnabled {
                        ForEach(wifiDevices) { dev in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(dev.name)
                                        .font(.body)
                                    Text("\(dev.room) • \(dev.turnOnURL?.isEmpty == false ? "Wi-Fi HTTP" : "Shortcut")")
                                        .font(.caption)
                                        .foregroundColor(.secondary)
                                }
                                Spacer()
                                Button {
                                    triggerQuickToggle(deviceId: "wifi:\(dev.id)")
                                } label: {
                                    Image(systemName: "power")
                                        .foregroundColor(.accentColor)
                                }
                                .buttonStyle(.borderless)
                            }
                        }
                        .onDelete(perform: deleteWiFiDevice)

                        Button {
                            showAddWiFiDeviceSheet = true
                        } label: {
                            Label("Добавить Wi-Fi / Shortcut устройство", systemImage: "plus.circle")
                        }
                    }
                } header: {
                    Label("2. Прямой Wi-Fi и Shortcuts", systemImage: "wifi")
                }

                // Секция 3: Apple HomeKit
                Section {
                    Toggle("Apple HomeKit", isOn: $homeKitEnabled)
                } header: {
                    Label("3. Apple HomeKit", systemImage: "homekit")
                } footer: {
                    Text("Для работы через ESign требуется сертификат с правом HomeKit.")
                }

                // Секция 4: Общий список обнаруженных устройств для нейросети
                Section {
                    if devices.isEmpty {
                        Text("Нажмите «Обновить устройства», чтобы синхронизировать список приборов для ИИ.")
                            .font(.footnote)
                            .foregroundColor(.secondary)
                    } else {
                        ForEach(devices) { device in
                            HStack {
                                Image(systemName: iconForDomain(device.domain))
                                    .foregroundColor(.accentColor)
                                    .frame(width: 24)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(device.name)
                                        .font(.subheadline.weight(.medium))
                                    Text("\(device.room) • \(device.id)")
                                        .font(.caption2)
                                        .foregroundColor(.secondary)
                                }
                                Spacer()
                                Text(device.state)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                        }
                    }

                    Button {
                        Task { await refreshAllDevices() }
                    } label: {
                        HStack {
                            Label("Обновить устройства", systemImage: "arrow.triangle.2.circlepath")
                            if isSyncing {
                                Spacer()
                                ProgressView()
                            }
                        }
                    }
                    .disabled(isSyncing)
                } header: {
                    Text("Активные устройства для модели (\(devices.count))")
                } footer: {
                    if !statusMessage.isEmpty {
                        Text(statusMessage)
                    }
                }
            }
            .navigationTitle("Умный дом")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Готово") {
                        dismiss()
                    }
                }
            }
            .sheet(isPresented: $showAddWiFiDeviceSheet) {
                AddWiFiDeviceView { newDevice in
                    let backend = DirectWiFiAndShortcutsBackend()
                    backend.addOrUpdateDevice(newDevice)
                    reloadStoredWiFiDevices()
                    Task { await refreshAllDevices() }
                }
            }
            .onAppear {
                reloadStoredWiFiDevices()
                Task { await refreshAllDevices() }
            }
        }
    }

    private func reloadStoredWiFiDevices() {
        if let data = UserDefaults.standard.data(forKey: "com.llmfarm.custom_wifi_devices_v1"),
           let decoded = try? JSONDecoder().decode([CustomWiFiDeviceConfig].self, from: data) {
            self.wifiDevices = decoded
        }
    }

    private func deleteWiFiDevice(at offsets: IndexSet) {
        wifiDevices.remove(atOffsets: offsets)
        DirectWiFiAndShortcutsBackend().saveDevices(wifiDevices)
        Task { await refreshAllDevices() }
    }

    private func buildActiveBackend() -> CompositeSmartHomeBackend {
        var list: [SmartHomeBackend] = []
        if wifiDirectEnabled {
            list.append(DirectWiFiAndShortcutsBackend(initialDevices: wifiDevices))
        }
        if haEnabled, let url = URL(string: haServerURL.trimmingCharacters(in: .whitespacesAndNewlines)), !haToken.isEmpty {
            list.append(HomeAssistantRESTBackend(baseURL: url, longLivedToken: haToken))
        }
        if homeKitEnabled {
            list.append(AppleHomeKitBackend())
        }
        return CompositeSmartHomeBackend(backends: list)
    }

    private func refreshAllDevices() async {
        isSyncing = true
        statusMessage = ""
        let composite = buildActiveBackend()
        if let fetched = try? await composite.fetchDevices() {
            await MainActor.run {
                self.devices = fetched
                self.isSyncing = false
                self.statusMessage = "Синхронизировано устройств: \(fetched.count)"
            }
        } else {
            await MainActor.run {
                self.isSyncing = false
                self.statusMessage = "Не удалось получить список устройств."
            }
        }
    }

    private func triggerQuickToggle(deviceId: String) {
        let composite = buildActiveBackend()
        let cmd = SmartHomeCommand(action: "toggle", entity_id: deviceId, value: "none", reply: "")
        Task {
            _ = try? await composite.execute(command: cmd)
        }
    }

    private func iconForDomain(_ domain: String) -> String {
        switch domain {
        case "light": return "lightbulb.fill"
        case "switch": return "powerplug.fill"
        case "climate": return "thermometer.medium"
        case "cover": return "blinds.vertical.closed"
        case "fan": return "fan.fill"
        default: return "house.fill"
        }
    }
}

/// Форма добавления нового Wi-Fi HTTP устройства или Apple Shortcut
private struct AddWiFiDeviceView: View {
    @Environment(\.dismiss) private var dismiss

    @State private var name: String = ""
    @State private var room: String = "Зал"
    @State private var domain: String = "light"
    @State private var mode: Int = 0 // 0 = Wi-Fi HTTP, 1 = Apple Shortcut

    @State private var turnOnURL: String = ""
    @State private var turnOffURL: String = ""
    @State private var shortcutOnName: String = ""
    @State private var shortcutOffName: String = ""

    let onSave: (CustomWiFiDeviceConfig) -> Void

    var body: some View {
        NavigationStack {
            Form {
                Section("Основное") {
                    TextField("Название (напр. Люстра)", text: $name)
                    TextField("Комната (напр. Кухня)", text: $room)
                    Picker("Тип", selection: $domain) {
                        Text("Свет").tag("light")
                        Text("Розетка / Реле").tag("switch")
                        Text("Сценарий").tag("scene")
                    }
                }

                Section("Способ управления") {
                    Picker("Протокол", selection: $mode) {
                        Text("Локальный Wi-Fi HTTP").tag(0)
                        Text("Быстрые команды (Shortcuts)").tag(1)
                    }
                    .pickerStyle(.segmented)

                    if mode == 0 {
                        TextField("URL включения (http://192.168...)", text: $turnOnURL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                        TextField("URL выключения (http://192.168...)", text: $turnOffURL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                    } else {
                        TextField("Имя команды для включения", text: $shortcutOnName)
                        TextField("Имя команды для выключения", text: $shortcutOffName)
                    }
                }
            }
            .navigationTitle("Новое устройство")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Отмена") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Сохранить") {
                        let slug = name.lowercased()
                            .replacingOccurrences(of: " ", with: "_")
                            .filter { $0.isLetter || $0.isNumber || $0 == "_" }
                        let device = CustomWiFiDeviceConfig(
                            id: slug.isEmpty ? UUID().uuidString : slug,
                            name: name,
                            room: room,
                            domain: domain,
                            turnOnURL: mode == 0 ? turnOnURL : nil,
                            turnOffURL: mode == 0 ? turnOffURL : nil,
                            shortcutOnName: mode == 1 ? shortcutOnName : nil,
                            shortcutOffName: mode == 1 ? shortcutOffName : nil
                        )
                        onSave(device)
                        dismiss()
                    }
                    .disabled(name.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            }
        }
    }
}
