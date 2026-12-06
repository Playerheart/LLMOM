//
//  LLMFarm/Lib/VoiceAssistantManager.swift
//  LLMFarm
//

import Foundation
import AVFoundation
import Speech
import SwiftUI

enum TTSVoicePreset: String, CaseIterable, Identifiable {
    case autoBest = "auto"
    case aliceStyle = "alice"
    case siriFemale = "siri_female"
    case milenaEnhanced = "milena"
    case maleDeep = "male_deep"

    var id: String { rawValue }

    var titleKey: LocalizedStringKey {
        switch self {
        case .autoBest: return "voice.preset.auto"
        case .aliceStyle: return "voice.preset.alice"
        case .siriFemale: return "voice.preset.siriFemale"
        case .milenaEnhanced: return "voice.preset.milena"
        case .maleDeep: return "voice.preset.male"
        }
    }
}

@MainActor
final class VoiceAssistantManager: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {

    static let shared = VoiceAssistantManager()

    @Published var isRecording: Bool = false
    @Published var isSpeaking: Bool = false
    @Published var speakingMessageID: UUID? = nil
    @Published var recognizedText: String = ""
    @Published var voiceError: String? = nil

    @Published var selectedVoicePreset: TTSVoicePreset {
        didSet {
            UserDefaults.standard.set(selectedVoicePreset.rawValue, forKey: "tts_voice_preset")
        }
    }

    @Published var autoSpeakStreaming: Bool {
        didSet {
            UserDefaults.standard.set(autoSpeakStreaming, forKey: "tts_auto_speak_streaming")
        }
    }

    private let audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let speechRecognizer = SFSpeechRecognizer(locale: Locale.current) ?? SFSpeechRecognizer(locale: Locale(identifier: "ru-RU"))
    private let synthesizer = AVSpeechSynthesizer()

    private var streamingMessageID: UUID? = nil
    private var spokenCharacterOffset: Int = 0

    private override init() {
        let savedPreset = UserDefaults.standard.string(forKey: "tts_voice_preset") ?? TTSVoicePreset.aliceStyle.rawValue
        self.selectedVoicePreset = TTSVoicePreset(rawValue: savedPreset) ?? .aliceStyle
        self.autoSpeakStreaming = UserDefaults.standard.bool(forKey: "tts_auto_speak_streaming")
        super.init()
        synthesizer.delegate = self
    }

    // MARK: - Speech-to-Text

    func toggleRecording(onTextUpdate: @escaping (String) -> Void) {
        if isRecording {
            stopRecording()
        } else {
            startRecording(onTextUpdate: onTextUpdate)
        }
    }

    func startRecording(onTextUpdate: @escaping (String) -> Void) {
        stopSpeaking()
        voiceError = nil

        SFSpeechRecognizer.requestAuthorization { [weak self] authStatus in
            Task { @MainActor in
                guard let self = self else { return }
                guard authStatus == .authorized else {
                    self.voiceError = NSLocalizedString("voice.error.permissionDenied", comment: "")
                    return
                }

                #if os(iOS)
                let handlePermission: @Sendable (Bool) -> Void = { [weak self] granted in
                    Task { @MainActor in
                        guard let self = self else { return }
                        if granted {
                            self.beginAudioSessionAndRecognize(onTextUpdate: onTextUpdate)
                        } else {
                            self.voiceError = NSLocalizedString("voice.error.micDenied", comment: "")
                        }
                    }
                }

                if #available(iOS 17.0, *) {
                    AVAudioApplication.requestRecordPermission(completionHandler: handlePermission)
                } else {
                    AVAudioSession.sharedInstance().requestRecordPermission(handlePermission)
                }
                #else
                self.beginAudioSessionAndRecognize(onTextUpdate: onTextUpdate)
                #endif
            }
        }
    }

    private func beginAudioSessionAndRecognize(onTextUpdate: @escaping (String) -> Void) {
        stopRecording()

        guard let recognizer = speechRecognizer, recognizer.isAvailable else {
            voiceError = NSLocalizedString("voice.error.unavailable", comment: "")
            return
        }

        #if os(iOS)
        do {
            let audioSession = AVAudioSession.sharedInstance()
            try audioSession.setCategory(.playAndRecord, mode: .measurement, options: [.duckOthers, .defaultToSpeaker])
            try audioSession.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            voiceError = error.localizedDescription
            return
        }
        #endif

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if #available(iOS 13.0, macOS 10.15, *) {
            request.requiresOnDeviceRecognition = recognizer.supportsOnDeviceRecognition
        }
        self.recognitionRequest = request

        let inputNode = audioEngine.inputNode
        let recordingFormat = inputNode.outputFormat(forBus: 0)
        inputNode.removeTap(onBus: 0)
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: recordingFormat) { buffer, _ in
            request.append(buffer)
        }

        audioEngine.prepare()
        do {
            try audioEngine.start()
            isRecording = true
        } catch {
            voiceError = error.localizedDescription
            stopRecording()
            return
        }

        recognitionTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            Task { @MainActor in
                guard let self = self else { return }
                if let result = result {
                    let transcript = result.bestTranscription.formattedString
                    self.recognizedText = transcript
                    onTextUpdate(transcript)
                }
                if error != nil || (result?.isFinal ?? false) {
                    self.stopRecording()
                }
            }
        }
    }

    func stopRecording() {
        if audioEngine.isRunning {
            audioEngine.stop()
            audioEngine.inputNode.removeTap(onBus: 0)
        }
        recognitionRequest?.endAudio()
        recognitionRequest = nil
        recognitionTask?.cancel()
        recognitionTask = nil
        isRecording = false

        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    // MARK: - Text-to-Speech (Потоковый и по клику)

    func beginStreamingSession(for messageID: UUID) {
        if autoSpeakStreaming {
            startLiveStreamSpeech(for: messageID, currentText: "")
        }
    }

    func startLiveStreamSpeech(for messageID: UUID, currentText: String) {
        stopRecording()
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        streamingMessageID = messageID
        spokenCharacterOffset = 0
        speakingMessageID = messageID
        isSpeaking = true
        activatePlaybackSession()
        if !currentText.isEmpty {
            appendStreamingText(currentText, messageID: messageID, isFinal: false)
        }
    }

    func appendStreamingText(_ fullText: String, messageID: UUID, isFinal: Bool) {
        guard streamingMessageID == messageID, isSpeaking else { return }

        let cleaned = sanitizeForSpeech(fullText)
        guard cleaned.count > spokenCharacterOffset else { return }

        let startIndex = cleaned.index(cleaned.startIndex, offsetBy: spokenCharacterOffset)
        let pending = String(cleaned[startIndex...])

        if isFinal {
            let chunk = pending.trimmingCharacters(in: .whitespacesAndNewlines)
            spokenCharacterOffset = cleaned.count
            if !chunk.isEmpty {
                enqueueUtterance(chunk, isCyrillic: containsCyrillic(chunk))
            }
            streamingMessageID = nil
            return
        }

        if let boundaryRange = pending.range(of: "[.!?\\n]+\\s*", options: .regularExpression) {
            let sentence = String(pending[..<boundaryRange.upperBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            let consumedCount = pending.distance(from: pending.startIndex, to: boundaryRange.upperBound)
            spokenCharacterOffset += consumedCount
            if !sentence.isEmpty {
                enqueueUtterance(sentence, isCyrillic: containsCyrillic(sentence))
            }
        }
    }

    func toggleSpeak(text: String, messageID: UUID, isPredicting: Bool = false) {
        if isSpeaking && speakingMessageID == messageID {
            stopSpeaking()
        } else if isPredicting {
            startLiveStreamSpeech(for: messageID, currentText: text)
        } else {
            speak(text: text, messageID: messageID)
        }
    }

    func speak(text: String, messageID: UUID) {
        stopRecording()
        streamingMessageID = nil
        spokenCharacterOffset = 0
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }

        let cleanText = sanitizeForSpeech(text)
        guard !cleanText.isEmpty else { return }

        activatePlaybackSession()
        speakingMessageID = messageID
        isSpeaking = true
        enqueueUtterance(cleanText, isCyrillic: containsCyrillic(cleanText))
    }

    func previewCurrentVoice() {
        let sample = "Привет! Я твой локальный голосовой ассистент. Готова помочь с любыми вопросами."
        speak(text: sample, messageID: UUID())
    }

    func stopSpeaking() {
        streamingMessageID = nil
        spokenCharacterOffset = 0
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
        speakingMessageID = nil
    }

    private func activatePlaybackSession() {
        #if os(iOS)
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .default, options: [.duckOthers])
            try session.setActive(true)
        } catch {
            print("AVAudioSession playback error: \(error.localizedDescription)")
        }
        #endif
    }

    private func enqueueUtterance(_ text: String, isCyrillic: Bool) {
        let utterance = AVSpeechUtterance(string: text)
        let langPrefix = isCyrillic ? "ru" : "en"
        let availableVoices = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix(langPrefix) }

        let enhancedVoices = availableVoices.sorted { lhs, rhs in
            lhs.quality.rawValue > rhs.quality.rawValue
        }

        switch selectedVoicePreset {
        case .autoBest:
            utterance.voice = enhancedVoices.first ?? AVSpeechSynthesisVoice(language: isCyrillic ? "ru-RU" : "en-US")
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate
            utterance.pitchMultiplier = 1.0

        case .aliceStyle:
            let femalePreferred = enhancedVoices.first(where: {
                let n = $0.name.lowercased()
                return n.contains("katya") || n.contains("катя") || n.contains("siri") || n.contains("ava") || n.contains("zoe") || $0.gender == .female
            }) ?? enhancedVoices.first
            utterance.voice = femalePreferred ?? AVSpeechSynthesisVoice(language: isCyrillic ? "ru-RU" : "en-US")
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate * 1.04
            utterance.pitchMultiplier = 1.12

        case .siriFemale:
            let siriVoice = enhancedVoices.first(where: {
                let n = $0.name.lowercased()
                return n.contains("siri") || n.contains("katya") || n.contains("катя") || n.contains("samantha")
            }) ?? enhancedVoices.first
            utterance.voice = siriVoice ?? AVSpeechSynthesisVoice(language: isCyrillic ? "ru-RU" : "en-US")
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate * 0.98
            utterance.pitchMultiplier = 1.03

        case .milenaEnhanced:
            let milenaVoice = enhancedVoices.first(where: {
                let n = $0.name.lowercased()
                return n.contains("milena") || n.contains("милена")
            }) ?? enhancedVoices.first
            utterance.voice = milenaVoice ?? AVSpeechSynthesisVoice(language: isCyrillic ? "ru-RU" : "en-US")
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate
            utterance.pitchMultiplier = 1.0

        case .maleDeep:
            let maleVoice = enhancedVoices.first(where: {
                let n = $0.name.lowercased()
                return n.contains("yuri") || n.contains("юрий") || n.contains("daniel") || n.contains("alex") || $0.gender == .male
            }) ?? enhancedVoices.first
            utterance.voice = maleVoice ?? AVSpeechSynthesisVoice(language: isCyrillic ? "ru-RU" : "en-US")
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate * 0.96
            utterance.pitchMultiplier = 0.88
        }

        utterance.volume = 1.0
        synthesizer.speak(utterance)
    }

    private func sanitizeForSpeech(_ text: String) -> String {
        return text
            .replacingOccurrences(of: "<think>[\\s\\S]*?</think>", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "```[\\s\\S]*?```", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "[#*`_>•]", with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func containsCyrillic(_ text: String) -> Bool {
        return text.range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in
            if !synthesizer.isSpeaking && self.streamingMessageID == nil {
                self.isSpeaking = false
                self.speakingMessageID = nil
            }
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.isSpeaking = false
            self.speakingMessageID = nil
            self.streamingMessageID = nil
        }
    }
}
