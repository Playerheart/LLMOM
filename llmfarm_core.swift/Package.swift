// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "llmfarm_core",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "llmfarm_core",
            targets: ["llmfarm_core"]
        )
    ],
    targets: [
        .binaryTarget(
            name: "llama",
            path: "llama.cpp/build-apple/llama.xcframework"
        ),
        .target(
            name: "llmfarm_core",
            dependencies: ["llama"],
            path: "Sources/llmfarm_core",
            swiftSettings: [
                .interoperabilityMode(.C)
            ],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("Accelerate")
            ]
        )
    ]
)
