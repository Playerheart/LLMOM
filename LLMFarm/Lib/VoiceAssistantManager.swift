//
//  LLMFarm/Lib/VoiceAssistantManager.swift
//  LLMFarm
//

import Foundation
import AVFoundation
import Speech
import SwiftUI

@MainActor
final class VoiceAssistantManager: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {

    static let shared = VoiceAssistantManager()

    @Published var isRecording: Bool = false
    @Published var isSpeaking: Bool = false
    @Published var speakingMessageID: UUID? = nil
    @Published var recognizedText: String = ""
    @Published var voiceError: String? = nil

    private let audioEngine = AVAudioEngine()
    private var recognitionRequest: SFSpeechAudioBufferRecognitionRequest?
    private var recognitionTask: SFSpeechRecognitionTask?
    private let speechRecognizer = SFSpeechRecognizer(locale: Locale.current) ?? SFSpeechRecognizer(locale: Locale(identifier: "ru-RU"))
    private let synthesizer = AVSpeechSynthesizer()

    private override init() {
        super.init()
        synthesizer.delegate = self
    }

    // MARK: - Speech-to-Text (Офлайн распознавание речи)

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

    // MARK: - Text-to-Speech (Озвучивание ответов даже в беззвучном режиме)

    func toggleSpeak(text: String, messageID: UUID) {
        if isSpeaking && speakingMessageID == messageID {
            stopSpeaking()
        } else {
            speak(text: text, messageID: messageID)
        }
    }

    func speak(text: String, messageID: UUID) {
        stopRecording()
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }

        let cleanText = text
            .replacingOccurrences(of: "```[\\s\\S]*?```", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "[#*`_>•]", with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard !cleanText.isEmpty else { return }

        #if os(iOS)
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .default, options: [.duckOthers])
            try session.setActive(true)
        } catch {
            print("AVAudioSession playback error: \(error.localizedDescription)")
        }
        #endif

        let utterance = AVSpeechUtterance(string: cleanText)
        let isCyrillic = cleanText.range(of: "[А-Яа-яЁё]", options: .regularExpression) != nil
        let targetLang = isCyrillic ? "ru-RU" : "en-US"
        if let preferredVoice = AVSpeechSynthesisVoice(language: targetLang) {
            utterance.voice = preferredVoice
        } else {
            utterance.voice = AVSpeechSynthesisVoice.speechVoices().first(where: { $0.language.hasPrefix(isCyrillic ? "ru" : "en") })
        }
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.volume = 1.0

        speakingMessageID = messageID
        isSpeaking = true
        synthesizer.speak(utterance)
    }

    func stopSpeaking() {
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        isSpeaking = false
        speakingMessageID = nil
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.isSpeaking = false
            self.speakingMessageID = nil
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor in
            self.isSpeaking = false
            self.speakingMessageID = nil
        }
    }
}
