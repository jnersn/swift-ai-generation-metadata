@testable import AIGenerationMetadata
import XCTest

final class GenerationMetadataTests: XCTestCase {
    private func png(_ key: String, _ text: String) throws -> ExtractedMediaMetadata {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
        defer { try? FileManager.default.removeItem(at: url) }
        try XCTUnwrap(TestImage.png(textChunks: [key: text])).write(to: url)
        return MediaMetadataExtractor.extract(from: url)
    }

    func testNegativeOnlyInfotext() throws {
        let result = try png("parameters", "Negative prompt: blur\nnoise\nSteps: 25, Seed: 21")
        XCTAssertEqual(result.prompt, "")
        XCTAssertEqual(result.negativePrompt, "blur\nnoise")
        XCTAssertEqual(result.seed, "21")
    }

    func testEncoderVariantsAndLinkedLongPrompt() throws {
        for (type, fields, expected) in [
            ("CLIPTextEncodeFlux", #""clip_l":"short","t5xxl":["4",0]"#, "long"),
            ("CLIPTextEncodeSD3", #""t5xxl":"","clip_g":"sun""#, "sun"),
            ("CLIPTextEncodeHiDream", #""clip_l":"dawn""#, "dawn"),
            ("TextEncodeQwenImageEditPlus", #""prompt":"rain""#, "rain"),
            ("TextEncodeHunyuanVideo_ImageToVideo", #""prompt":"birds""#, "birds")
        ] {
            let result = try png("prompt", """
            {
              "1":{"class_type":"CLIPTextEncodeFlux","inputs":{"t5xxl":"blur"}},
              "2":{"class_type":"\(type)","inputs":{\(fields)}},
              "3":{"class_type":"KSampler","inputs":{"positive":["2",0],"negative":["1",0]}},
              "4":{"class_type":"Primitive","inputs":{"value":"long"}}
            }
            """)
            XCTAssertEqual(result.prompt, expected, type)
            XCTAssertEqual(result.negativePrompt, "blur", type)
        }
    }

    func testFallbackExcludesNegativeAndUnrelatedNodes() throws {
        let result = try png("prompt", """
        {
          "1":{"class_type":"TextEncodeQwenImageEdit","inputs":{"prompt":"negative"}},
          "2":{"class_type":"Other","inputs":{"prompt":"unrelated"}},
          "3":{"class_type":"KSampler","inputs":{"negative":["1",0]}},
          "4":{"class_type":"CLIPTextEncodeFlux","inputs":{"t5xxl":"flowers"}}
        }
        """)
        XCTAssertEqual(result.prompt, "flowers")
        XCTAssertEqual(result.negativePrompt, "negative")
    }

    func testSelectorAndPrimitiveStrings() throws {
        for fields in [#""sampler_name":"euler","scheduler":"normal""#, #""string":"euler""#] {
            let scheduler = fields.contains("scheduler") ? #"["1",1]"# : #"["2",0]"#
            let result = try png("prompt", """
            {
              "1":{"class_type":"Selector","inputs":{\(fields)}},
              "2":{"class_type":"Primitive","inputs":{"value":"normal"}},
              "3":{"class_type":"KSamplerAdvanced","inputs":{"sampler_name":["1",0],"scheduler":\(scheduler)}}
            }
            """)
            XCTAssertEqual(result.sampler, "euler")
            XCTAssertEqual(result.scheduler, "normal")
        }
    }

    func testSavedCogVideoBranchWinsOverPreviewAndUnconnectedSampler() {
        let result = VideoMetadataExtractor.parseAIMetadata(from: ["""
        {
          "1":{"class_type":"PreviewImage","inputs":{"images":["12",0]}},
          "3":{"class_type":"DownloadAndLoadCogVideoModel","inputs":{"model":"THUDM/CogVideoX-5b-I2V"}},
          "5":{"class_type":"CogVideoTextEncode","inputs":{"prompt":"a kite"}},
          "6":{"class_type":"CogVideoTextEncode","inputs":{"prompt":"blur"}},
          "8":{"class_type":"CogVideoSampler","inputs":{"positive":["5",0],"negative":["6",0],"model":["3",0],
               "steps":25,"seed":42,"cfg":6,"scheduler":"CogVideoXDDIM","denoise_strength":0.8}},
          "9":{"class_type":"CogVideoDecode","inputs":{"samples":["8",0]}},
          "10":{"class_type":"CreateVideo","inputs":{"images":["9",0]}},
          "11":{"class_type":"SaveVideo","inputs":{"video":["10",0]}},
          "12":{"class_type":"KSampler","inputs":{"seed":999}}
        }
        """])
        XCTAssertEqual(result.sourcePlatform, "ComfyUI")
        XCTAssertEqual(result.prompt, "a kite")
        XCTAssertEqual(result.negativePrompt, "blur")
        XCTAssertEqual(result.model, "THUDM/CogVideoX-5b-I2V")
        XCTAssertEqual(result.steps, 25)
        XCTAssertEqual(result.seed, "42")
        XCTAssertEqual(result.guidanceScale, 6)
        XCTAssertEqual(result.scheduler, "CogVideoXDDIM")
        XCTAssertEqual(result.denoise, 0.8)
    }
}
