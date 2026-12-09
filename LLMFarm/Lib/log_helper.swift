import Foundation

final class OutputListener {
    let inputPipe = Pipe()
    let outputPipe = Pipe()

    private let lock = NSLock()
    private var buffer = ""
    private let maxBufferLength = 32_768

    var contents: String {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }

    init() {
        let outPipe = Pipe()
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] fileHandle in
            let data = fileHandle.availableData
            if data.isEmpty {
                fileHandle.readabilityHandler = nil
            } else if let chunk = String(data: data, encoding: .utf8), let self = self {
                self.lock.lock()
                self.buffer.append(chunk)
                if self.buffer.count > self.maxBufferLength {
                    self.buffer.removeFirst(self.buffer.count - self.maxBufferLength)
                }
                self.lock.unlock()
            }
        }

        setvbuf(stdout, nil, _IONBF, 0)
        dup2(outPipe.fileHandleForWriting.fileDescriptor, STDOUT_FILENO)
    }
}

extension InferenceDiagnosticsManager {
    func startSession(modelName: String, promptChars: Int) {
        // Совместимый входной метод для старта сессии инференса
        _ = (modelName, promptChars)
    }
}
