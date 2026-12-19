/*
 * Copyright (C) 2025 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "BackendTest.h"
#include "Lifetimes.h"
#include "Shader.h"
#include "Skip.h"
#include "TrianglePrimitive.h"

#include "webgpu/WebGPUDriver.h"
#include "webgpu/WebGPUTexture.h"
#include "webgpu/WebGPUTextureHelpers.h"

#include <private/backend/BackendUtils.h>

#include <backend/DriverEnums.h>
#include <backend/Handle.h>

#include <utils/Panic.h>

#include <gtest/gtest.h>
#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// Tests of Driver::importTexture() on the WebGPU backend: a texture that was created on the
// engine's own WebGPU device, as another renderer sharing the device would, is imported and then
// sampled by Filament.
//
// A 2D imported texture is kSize x kSize and each of its columns has its own color, so that every
// pixel of the result tells which texel was sampled. Since a column has a single color, the result
// doesn't depend on the vertical orientation, which differs between backends. The other texture
// types (2D array, cubemap, cube array, 3D) have a single color per layer (array layer, cube face
// or 3D slice), so that the result doesn't depend on where in the layer the shader samples, which
// for a cube face depends on conventions: the result tells which layer was sampled instead.

namespace test {

using namespace filament;
using namespace filament::backend;

// The tests' access to the driver's private parts: its device, which imported textures must be
// created on.
struct WebGPUImportTextureTestPeer {
    static wgpu::Device const& device(WebGPUDriver const& driver) noexcept {
        return driver.mDevice;
    }

    static HwTexture const& texture(WebGPUDriver& driver, Handle<HwTexture> const handle) {
        return *driver.handleCast<WebGPUTexture>(handle);
    }

    // The import, straight on the driver and outside the command stream, so that a panic leaves
    // no half-executed command behind.
    static void importTexture(WebGPUDriver& driver, intptr_t const id, SamplerType const target,
            uint8_t const levels, TextureFormat const format, uint8_t const samples,
            uint32_t const width, uint32_t const height, uint32_t const depth,
            TextureUsage const usage) {
        driver.importTextureCommon(driver.importTextureS(), id, target, levels, format, samples,
                width, height, depth, usage, /* asynchronous = */ false, {});
    }
};

namespace {

constexpr uint32_t kSize = 16;   // of the imported textures and of the render target sampling them
constexpr uint8_t kGreen = 0x40; // the green and blue of every texel
constexpr uint8_t kBlue = 0x80;

struct RGBA {
    uint8_t r, g, b, a;

    bool operator==(RGBA const&) const = default;
};

std::ostream& operator<<(std::ostream& out, RGBA const& c) {
    return out << "{ " << +c.r << ", " << +c.g << ", " << +c.b << ", " << +c.a << " }";
}

// The color of column x of a 2D imported texture: the red channel is the column index, scaled.
constexpr RGBA columnColor(uint32_t const x) {
    return { uint8_t(x * (256 / kSize)), kGreen, kBlue, 0xff };
}

// The color of a whole layer of an imported texture of another type: the red channel is the layer
// index.
constexpr RGBA layerColor(uint32_t const layer) { return { uint8_t(layer), kGreen, kBlue, 0xff }; }

std::string const kTexturedVertexShader = R"(#version 450 core
layout(location = 0) in vec4 mesh_position;
layout(location = 0) out vec2 uv;

void main() {
    gl_Position = vec4(mesh_position.xy, 0.0, 1.0);
    uv = (mesh_position.xy * 0.5 + 0.5);
#if defined(TARGET_VULKAN_ENVIRONMENT)
    // In Vulkan, clip space is Y-down. In OpenGL, Metal and WebGPU, clip space is Y-up.
    gl_Position.y = -gl_Position.y;
#endif
})";

// Samples test_tex at {coordinates}, a GLSL expression that fits {samplerType}.
std::string const kTexturedFragmentShaderTemplate = R"(#version 450 core
precision mediump int; precision highp float;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;

layout(binding = 0, set = 0) uniform {samplerType} test_tex;

void main() {
    fragColor = textureLod(test_tex, {coordinates}, 0.0);
})";

std::string substitute(std::string text, char const* const placeholder, char const* const value) {
    size_t const found = text.find(placeholder);
    if (found == std::string::npos) {
        ADD_FAILURE() << "no " << placeholder << " in the shader template";
        return text;
    }
    return text.replace(found, std::string_view(placeholder).size(), value);
}

std::string texturedFragmentShader(char const* const samplerType, char const* const coordinates) {
    return substitute(substitute(kTexturedFragmentShaderTemplate, "{samplerType}", samplerType),
            "{coordinates}", coordinates);
}

char const* glslSamplerType(SamplerType const samplerType) {
    switch (samplerType) {
        case SamplerType::SAMPLER_2D:
        case SamplerType::SAMPLER_EXTERNAL:
            return "sampler2D";
        case SamplerType::SAMPLER_2D_ARRAY:
            return "sampler2DArray";
        case SamplerType::SAMPLER_CUBEMAP:
            return "samplerCube";
        case SamplerType::SAMPLER_3D:
            return "sampler3D";
        case SamplerType::SAMPLER_CUBEMAP_ARRAY:
            return "samplerCubeArray";
    }
}

DescriptorType floatDescriptorType(SamplerType const samplerType) {
    switch (samplerType) {
        case SamplerType::SAMPLER_2D:
        case SamplerType::SAMPLER_EXTERNAL:
            return DescriptorType::SAMPLER_2D_FLOAT;
        case SamplerType::SAMPLER_2D_ARRAY:
            return DescriptorType::SAMPLER_2D_ARRAY_FLOAT;
        case SamplerType::SAMPLER_CUBEMAP:
            return DescriptorType::SAMPLER_CUBE_FLOAT;
        case SamplerType::SAMPLER_3D:
            return DescriptorType::SAMPLER_3D_FLOAT;
        case SamplerType::SAMPLER_CUBEMAP_ARRAY:
            return DescriptorType::SAMPLER_CUBE_ARRAY_FLOAT;
    }
}

void signalCallback(void* const user, AsyncCallStatus const status) {
    EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
    *static_cast<bool*>(user) = true;
}

// What the read-back of a sampling test must show, and whether it ran at all. The driver runs
// the callback before flushAndWait() returns.
struct ReadBack {
    bool callbackRan = false;
    // The color of every pixel, unless perColumn.
    RGBA color{};
    // Whether the pixel of column x must show columnColor(x) instead.
    bool perColumn = false;
};

} // namespace

// The format mapping used when importing: the inverse of toWGPUTextureFormat().

TEST(ToFilamentTextureFormat, IsTheInverseOfToWGPUTextureFormat) {
    // Every Filament format that has a WebGPU format must be found back from it, i.e. the table
    // must not have drifted from toWGPUTextureFormat() when formats are added there.
    for (uint32_t i = 0; i <= uint32_t(TextureFormat::SRGB_ALPHA_BPTC_UNORM); i++) {
        TextureFormat const format = static_cast<TextureFormat>(i);
        wgpu::TextureFormat const wgpuFormat = toWGPUTextureFormat(format);
        if (wgpuFormat == wgpu::TextureFormat::Undefined) {
            continue;
        }
        TextureFormat const imported = toFilamentTextureFormat(wgpuFormat);
        EXPECT_NE(imported, TextureFormat::UNUSED) << "Filament format " << i;
        EXPECT_EQ(toWGPUTextureFormat(imported), wgpuFormat) << "Filament format " << i;
    }
}

TEST(ToFilamentTextureFormat, PrefersTheFilamentFormatWithAsManyChannels) {
    // RGB8 and RGBA8 are both RGBA8Unorm, and RGB16F and RGBA16F are both RGBA16Float: the
    // 4-channel one of each group is the one picked, so that an imported texture keeps its alpha.
    for (wgpu::TextureFormat const wgpuFormat: { wgpu::TextureFormat::RGBA8Unorm,
             wgpu::TextureFormat::RGBA8UnormSrgb, wgpu::TextureFormat::RGBA8Snorm,
             wgpu::TextureFormat::RGBA8Uint, wgpu::TextureFormat::RGBA8Sint,
             wgpu::TextureFormat::RGBA16Float, wgpu::TextureFormat::RGBA16Uint,
             wgpu::TextureFormat::RGBA16Sint, wgpu::TextureFormat::RGBA32Float,
             wgpu::TextureFormat::RGBA32Uint, wgpu::TextureFormat::RGBA32Sint }) {
        TextureFormat const format = toFilamentTextureFormat(wgpuFormat);
        EXPECT_EQ(getFormatComponentCount(format), 4u)
                << "WebGPU format " << static_cast<uint32_t>(wgpuFormat);
        EXPECT_EQ(toWGPUTextureFormat(format), wgpuFormat);
    }
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::RGBA8Unorm), TextureFormat::RGBA8);
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::RGBA16Float), TextureFormat::RGBA16F);
    // Formats that a single Filament format maps to are found back exactly.
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::R8Unorm), TextureFormat::R8);
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::Depth32Float), TextureFormat::DEPTH32F);
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::ASTC4x4Unorm),
            TextureFormat::RGBA_ASTC_4x4);
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::BC1RGBAUnorm), TextureFormat::DXT1_RGBA);
}

TEST(ToFilamentTextureFormat, HasNoFilamentEquivalentForThese) {
    for (wgpu::TextureFormat const wgpuFormat:
            { wgpu::TextureFormat::Undefined, wgpu::TextureFormat::BGRA8Unorm,
                wgpu::TextureFormat::BGRA8UnormSrgb, wgpu::TextureFormat::R16Unorm,
                wgpu::TextureFormat::R16Snorm, wgpu::TextureFormat::RG16Unorm,
                wgpu::TextureFormat::RG16Snorm, wgpu::TextureFormat::RGBA16Unorm,
                wgpu::TextureFormat::RGBA16Snorm, wgpu::TextureFormat::RGB10A2Uint }) {
        EXPECT_EQ(toFilamentTextureFormat(wgpuFormat), TextureFormat::UNUSED)
                << "WebGPU format " << static_cast<uint32_t>(wgpuFormat);
    }
}

class WebGPUImportTexture : public BackendTest {
protected:
    WebGPUDriver& getWebGPUDriver() { return static_cast<WebGPUDriver&>(getDriver()); }

    // The engine's own WebGPU device: WebGPU only lets a device use textures created on that very
    // device, so this is the device the imported textures must be created on.
    wgpu::Device const& getWebGPUDevice() {
        return WebGPUImportTextureTestPeer::device(getWebGPUDriver());
    }

    // A kSize x height RGBA8 texture on the device with `layers` layers (or slices), that can be
    // sampled and written to.
    wgpu::Texture createTexture(wgpu::Device const& device, char const* const label,
            wgpu::TextureDimension const dimension, uint32_t const height = kSize,
            uint32_t const layers = 1, uint32_t const samples = 1) const {
        // WebGPU requires RenderAttachment on a multisampled texture.
        wgpu::TextureUsage const usage =
                wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                (samples > 1 ? wgpu::TextureUsage::RenderAttachment : wgpu::TextureUsage::None);
        wgpu::TextureDescriptor const descriptor{
            .label = label,
            .usage = usage,
            .dimension = dimension,
            .size = { kSize, height, layers },
            .format = wgpu::TextureFormat::RGBA8Unorm,
            .mipLevelCount = 1,
            .sampleCount = samples,
        };
        wgpu::Texture const texture = device.CreateTexture(&descriptor);
        EXPECT_TRUE(texture);
        return texture;
    }

    // Writes columnColor() into each column of the texture.
    void fillColumnColors(wgpu::Device const& device, wgpu::Texture const& texture) const {
        std::vector<RGBA> pixels(kSize * kSize);
        for (uint32_t y = 0; y < kSize; y++) {
            for (uint32_t x = 0; x < kSize; x++) {
                pixels[y * kSize + x] = columnColor(x);
            }
        }
        wgpu::TexelCopyTextureInfo const destination{
            .texture = texture,
            .mipLevel = 0,
            .origin = { 0, 0, 0 },
            .aspect = wgpu::TextureAspect::All,
        };
        wgpu::TexelCopyBufferLayout const layout{
            .bytesPerRow = kSize * sizeof(RGBA),
            .rowsPerImage = kSize,
        };
        wgpu::Extent3D const extent{ kSize, kSize, 1 };
        device.GetQueue().WriteTexture(&destination, pixels.data(), pixels.size() * sizeof(RGBA),
                &layout, &extent);
    }

    // Writes layerColor() into each of the `layers` layers of the texture, one layer being an
    // array layer, a cube face or a 3D slice.
    void fillLayerColors(wgpu::Device const& device, wgpu::Texture const& texture,
            uint32_t const layers) const {
        std::vector<RGBA> pixels(kSize * kSize, layerColor(0));
        for (uint32_t layer = 0; layer < layers; layer++) {
            std::fill(pixels.begin(), pixels.end(), layerColor(layer));
            wgpu::TexelCopyTextureInfo const destination{
                .texture = texture,
                .mipLevel = 0,
                .origin = { 0, 0, layer },
                .aspect = wgpu::TextureAspect::All,
            };
            wgpu::TexelCopyBufferLayout const layout{
                .bytesPerRow = kSize * sizeof(RGBA),
                .rowsPerImage = kSize,
            };
            wgpu::Extent3D const extent{ kSize, kSize, 1 };
            device.GetQueue().WriteTexture(&destination, pixels.data(),
                    pixels.size() * sizeof(RGBA), &layout, &extent);
        }
    }

    // The id to import `texture` with: a handle that carries a reference, which the import takes
    // over (see Texture::Builder::import()). A copy of the texture hands its reference over, the
    // texture keeps its own.
    static intptr_t handleCarryingAReference(wgpu::Texture const& texture) {
        return reinterpret_cast<intptr_t>(wgpu::Texture(texture).MoveToCHandle());
    }

    // Imports `texture` as a Filament texture of type `target`, kSize x kSize, with `depth` as
    // the builder's depth(): the number of array layers, slices or cubes, 1 for a cubemap.
    Handle<HwTexture> importTexture(wgpu::Texture const& texture, SamplerType const target,
            uint32_t const depth, TextureUsage const usage = TextureUsage::SAMPLEABLE) {
        return addCleanup(getDriverApi().importTexture(handleCarryingAReference(texture), target, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, depth, usage));
    }

    // Renders a full-screen triangle that samples `texture` at `coordinates` (see
    // texturedFragmentShader()), reads the kSize x kSize result back, and checks every pixel
    // against what `readBack` expects.
    void expectSampled(Handle<HwTexture> const texture, SamplerType const samplerType,
            char const* const coordinates, ReadBack readBack) {
        auto& api = getDriverApi();

        Handle<HwSwapChain> const swapChain =
                addCleanup(api.createSwapChainHeadless(kSize, kSize, 0));
        api.makeCurrent(swapChain, swapChain);

        Handle<HwTexture> const target = addCleanup(api.createTexture(SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1,
                TextureUsage::COLOR_ATTACHMENT | TextureUsage::SAMPLEABLE |
                        TextureUsage::BLIT_SRC));
        Handle<HwRenderTarget> const renderTarget = addCleanup(api.createRenderTarget(
                TargetBufferFlags::COLOR, kSize, kSize, 1, 0, { { target } }, {}, {}));

        TrianglePrimitive triangle(api);
        math::float2 const fullScreenVertices[3] = { { -1.0f, -1.0f }, { 3.0f, -1.0f },
            { -1.0f, 3.0f } };
        triangle.updateVertices(fullScreenVertices);

        filament::SamplerInterfaceBlock::SamplerInfo const samplerInfo{ "test", "tex", 0,
            samplerType, SamplerFormat::FLOAT, Precision::HIGH, false };
        Shader const shader(api, *mCleanup,
                ShaderConfig{ .vertexShader = kTexturedVertexShader,
                    .fragmentShader =
                            texturedFragmentShader(glslSamplerType(samplerType), coordinates),
                    .uniforms = {
                        { "test_tex", floatDescriptorType(samplerType), samplerInfo } } });

        DescriptorSetHandle const descriptorSet = shader.createDescriptorSet(api);
        api.updateDescriptorSetTexture(descriptorSet, 0, texture,
                SamplerParams{ .filterMag = SamplerMagFilter::NEAREST,
                    .filterMin = SamplerMinFilter::NEAREST });
        api.bindDescriptorSet(descriptorSet, 0, {});

        PipelineState state = getColorWritePipelineState();
        shader.addProgramToPipelineState(state);
        state.rasterState.disableBlending();
        state.primitiveType = PrimitiveType::TRIANGLES;
        state.vertexBufferInfo = triangle.getVertexBufferInfo();

        RenderPassParams params = getClearColorDepthRenderPass(math::double4(0, 0, 0, 1));
        params.viewport.width = kSize;
        params.viewport.height = kSize;

        api.beginFrame(0, 0, 0);
        api.beginRenderPass(renderTarget, params);
        api.bindPipeline(state);
        api.bindRenderPrimitive(triangle.getRenderPrimitive());
        api.draw2(0, 3, 1);
        api.endRenderPass();

        // Every pixel must show the expected color: it is what was sampled.
        void* const buffer = calloc(kSize * kSize, sizeof(RGBA));
        PixelBufferDescriptor descriptor(
                buffer, kSize * kSize * sizeof(RGBA), PixelDataFormat::RGBA, PixelDataType::UBYTE,
                [](void* const b, size_t const size, void* const user) {
                    ReadBack* const readBack = static_cast<ReadBack*>(user);
                    RGBA const* const pixels = static_cast<RGBA const*>(b);
                    for (size_t i = 0; i < size / sizeof(RGBA); i++) {
                        uint32_t const x = i % kSize;
                        RGBA const expected =
                                readBack->perColumn ? columnColor(x) : readBack->color;
                        RGBA const actual = pixels[i];
                        EXPECT_EQ(actual, expected) << "pixel " << i << " (column " << x << ")";
                    }
                    readBack->callbackRan = true;
                    free(b);
                },
                &readBack);
        api.readPixels(renderTarget, 0, 0, kSize, kSize, std::move(descriptor));

        api.commit(swapChain);
        api.endFrame(0);
        flushAndWait();
        // The checks above only run if the callback ran: a skipped read-back must not pass.
        EXPECT_TRUE(readBack.callbackRan) << "the readPixels() callback didn't run";
    }

    // The imported 2D texture must show the color of the column of each pixel.
    void expectSampledColumnColors(Handle<HwTexture> const texture) {
        expectSampled(texture, SamplerType::SAMPLER_2D, "uv", { .perColumn = true });
    }

    // The imported texture of another type must show the color of the layer that `coordinates`
    // samples.
    void expectSampledLayerColor(Handle<HwTexture> const texture, SamplerType const samplerType,
            char const* const coordinates, uint32_t const layer) {
        expectSampled(texture, samplerType, coordinates, { .color = layerColor(layer) });
    }
};

TEST_F(WebGPUImportTexture, ImportedTextureIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external =
            createTexture(device, "texture_imported_by_the_test", wgpu::TextureDimension::e2D);
    fillColumnColors(device, external);

    Handle<HwTexture> const imported =
            importTexture(external, SamplerType::SAMPLER_2D, /* depth = */ 1);

    expectSampledColumnColors(imported);
}

TEST_F(WebGPUImportTexture, ImportedTextureOutlivesTheImporter) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture external =
            createTexture(device, "texture_imported_by_the_test", wgpu::TextureDimension::e2D);
    fillColumnColors(device, external);

    // The import takes over the reference that handleCarryingAReference() hands over. The
    // importer releases its own reference right away, before the driver thread has run the
    // import: the texture must stay alive on the handed-over reference alone, before and while
    // the import runs.
    Handle<HwTexture> const imported =
            importTexture(external, SamplerType::SAMPLER_2D, /* depth = */ 1);
    external = nullptr;
    flushAndWait();

    expectSampledColumnColors(imported);
}

TEST_F(WebGPUImportTexture, ImportedTextureWithDefaultUsageIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external =
            createTexture(device, "texture_imported_by_the_test", wgpu::TextureDimension::e2D);
    fillColumnColors(device, external);

    // TextureUsage::DEFAULT is what the builder's usage() resolves to for an import. Its
    // UPLOADABLE maps to RenderAttachment, which the texture doesn't have: the view's usage must
    // be the texture's own, not the one derived from the Filament usage (the import warns).
    Handle<HwTexture> const imported = importTexture(external, SamplerType::SAMPLER_2D,
            /* depth = */ 1, TextureUsage::DEFAULT);

    expectSampledColumnColors(imported);
}

TEST_F(WebGPUImportTexture, ImportedTextureAsyncIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external =
            createTexture(device, "texture_imported_by_the_test", wgpu::TextureDimension::e2D);
    fillColumnColors(device, external);

    // R8 and RGBA8 have the same sample type but distinct WebGPU formats. Check the backend
    // metadata directly since normalized sampling alone would also work with the wrong size.
    auto& api = getDriverApi();
    bool imported = false;
    Handle<HwTexture> const handle = addCleanup(api.importTextureAsync(
            handleCarryingAReference(external), SamplerType::SAMPLER_2D, 1, TextureFormat::R8, 1,
            4, 4, 1, TextureUsage::SAMPLEABLE, nullptr, signalCallback, &imported));

    // The completion callback is fired by the driver's async job queue, which this backend only
    // makes progress on at a frame boundary, like a Renderer does every frame.
    for (int attempts = 0; !imported && attempts < 1000; attempts++) {
        api.skipFrame(SkipFrameFlags::NONE);
        flushAndWait();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(imported) << "importTextureAsync() didn't complete";
    HwTexture const& texture = WebGPUImportTextureTestPeer::texture(getWebGPUDriver(), handle);
    EXPECT_EQ(texture.format, TextureFormat::RGBA8);
    EXPECT_EQ(texture.width, kSize);
    EXPECT_EQ(texture.height, kSize);

    expectSampledColumnColors(handle);
}

// The layer count of the view of an imported texture must be that of the texture type: 1 for a
// 2D texture, the number of layers for a 2D array, 6 for a cubemap, 6 per cube for a cube array
// and 1 for a 3D texture, which has slices rather than layers. WebGPU rejects a view otherwise.

TEST_F(WebGPUImportTexture, Imported2DArrayIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    constexpr uint32_t kLayers = 4;
    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "a_2D_array_imported_by_the_test",
            wgpu::TextureDimension::e2D, kSize, kLayers);
    fillLayerColors(device, external, kLayers);

    Handle<HwTexture> const imported =
            importTexture(external, SamplerType::SAMPLER_2D_ARRAY, kLayers);

    expectSampledLayerColor(imported, SamplerType::SAMPLER_2D_ARRAY, "vec3(uv, 2.0)", 2);
}

TEST_F(WebGPUImportTexture, MipmapsOnlyUpdateImportedLayers) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    constexpr uint32_t kLayers = 12;
    wgpu::TextureDescriptor const descriptor{
        .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment |
                 wgpu::TextureUsage::CopyDst,
        .size = { kSize, kSize, kLayers },
        .format = wgpu::TextureFormat::RGBA8Unorm,
        .mipLevelCount = 2,
    };
    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const texture = device.CreateTexture(&descriptor);
    ASSERT_TRUE(texture);
    fillLayerColors(device, texture, kLayers);

    // Give the producer's mip a distinct color so that even clearing a hidden layer fails.
    constexpr RGBA kOriginal{ 0xff, 0, 0, 0xff };
    constexpr uint32_t kMipSize = kSize / 2;
    std::vector<RGBA> const pixels(kMipSize * kMipSize * kLayers, kOriginal);
    wgpu::TexelCopyTextureInfo const destination{ .texture = texture, .mipLevel = 1 };
    wgpu::TexelCopyBufferLayout const layout{
        .bytesPerRow = kMipSize * sizeof(RGBA), .rowsPerImage = kMipSize };
    wgpu::Extent3D const extent{ kMipSize, kMipSize, kLayers };
    device.GetQueue().WriteTexture(&destination, pixels.data(), pixels.size() * sizeof(RGBA),
            &layout, &extent);

    auto& api = getDriverApi();
    auto const importView = [&](SamplerType const target, uint32_t const depth) {
        return addCleanup(api.importTexture(handleCarryingAReference(texture), target, 2,
                TextureFormat::RGBA8, 1, kSize, kSize, depth, TextureUsage::SAMPLEABLE));
    };
    // Inspect both sides of each boundary via a separate view of the entire array at mip 1.
    constexpr auto array = SamplerType::SAMPLER_2D_ARRAY;
    Handle<HwTexture> const fullArray = importView(array, kLayers);
    Handle<HwTexture> const mip = addCleanup(api.createTextureView(fullArray, 1, 1));
    api.generateMipmaps(importView(SamplerType::SAMPLER_2D, 1));
    expectSampledLayerColor(mip, array, "vec3(uv, 0.0)", 0);
    expectSampled(mip, array, "vec3(uv, 1.0)", { .color = kOriginal });

    api.generateMipmaps(importView(SamplerType::SAMPLER_CUBEMAP, 1));
    expectSampledLayerColor(mip, array, "vec3(uv, 5.0)", 5);
    expectSampled(mip, array, "vec3(uv, 6.0)", { .color = kOriginal });
}

TEST_F(WebGPUImportTexture, Imported3DTextureIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    constexpr uint32_t kSlices = 4;
    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "a_3D_texture_imported_by_the_test",
            wgpu::TextureDimension::e3D, kSize, kSlices);
    fillLayerColors(device, external, kSlices);

    Handle<HwTexture> const imported = importTexture(external, SamplerType::SAMPLER_3D, kSlices);

    // The third slice, at the center of its depth range.
    expectSampledLayerColor(imported, SamplerType::SAMPLER_3D, "vec3(uv, 2.5 / 4.0)", 2);
}

TEST_F(WebGPUImportTexture, ImportedCubemapIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "a_cubemap_imported_by_the_test",
            wgpu::TextureDimension::e2D, kSize, 6);
    fillLayerColors(device, external, 6);

    Handle<HwTexture> const imported = importTexture(external, SamplerType::SAMPLER_CUBEMAP, 1);

    // The +Z face is the fifth layer in WebGPU's face order (+X, -X, +Y, -Y, +Z, -Z).
    expectSampledLayerColor(imported, SamplerType::SAMPLER_CUBEMAP, "vec3(0.0, 0.0, 1.0)", 4);
}

TEST_F(WebGPUImportTexture, ImportedCubemapShowsTheFirstCubeOnly) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    // Two cubes' worth of layers imported as a single cubemap: the view shows the first cube.
    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "a_cubemap_imported_by_the_test",
            wgpu::TextureDimension::e2D, kSize, 12);
    fillLayerColors(device, external, 12);

    Handle<HwTexture> const imported = importTexture(external, SamplerType::SAMPLER_CUBEMAP, 1);

    expectSampledLayerColor(imported, SamplerType::SAMPLER_CUBEMAP, "vec3(0.0, 0.0, 1.0)", 4);
}

TEST_F(WebGPUImportTexture, ImportedCubeArrayIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    // Three cubes: an out-of-range cube index is clamped to the last cube, so with two cubes a
    // wrong index would land on the last one and could not be told from a correct one.
    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "a_cube_array_imported_by_the_test",
            wgpu::TextureDimension::e2D, kSize, 18);
    fillLayerColors(device, external, 18);

    Handle<HwTexture> const imported =
            importTexture(external, SamplerType::SAMPLER_CUBEMAP_ARRAY, /* cubes = */ 3);

    // Cube 1's +Z face, its fifth layer: layer 1 x 6 + 4 = 10. The fourth coordinate is the cube
    // index, not the layer.
    expectSampledLayerColor(imported, SamplerType::SAMPLER_CUBEMAP_ARRAY,
            "vec4(0.0, 0.0, 1.0, 1.0)", 10);
}


// The refusals panic, like other misuse of this backend. A panic throws a utils::PreconditionPanic
// when Filament is built with exceptions, and aborts the process otherwise, in which case the
// statement is run in a forked child.
class WebGPUImportTextureRefusalTest : public WebGPUImportTexture {
protected:
    template<typename Statement>
    static void expectPanic(char const* const message, Statement const& statement) {
#if GTEST_HAS_EXCEPTIONS
        try {
            statement();
            ADD_FAILURE() << "no panic, expected one about: " << message;
        } catch (utils::PreconditionPanic const& e) {
            EXPECT_NE(std::string_view(e.what()).find(message), std::string_view::npos) << e.what();
        }
#else
        EXPECT_DEATH(statement(), message);
#endif
    }

    void importTextureNow(intptr_t const id, SamplerType const target, uint8_t const levels,
            TextureFormat const format, uint8_t const samples, uint32_t const width,
            uint32_t const height, uint32_t const depth, TextureUsage const usage) {
        WebGPUImportTextureTestPeer::importTexture(getWebGPUDriver(), id, target, levels, format,
                samples, width, height, depth, usage);
    }
};

TEST_F(WebGPUImportTextureRefusalTest, NullHandle) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    expectPanic("null WGPUTexture handle", [&] {
        importTextureNow(0, SamplerType::SAMPLER_2D, 1, TextureFormat::RGBA8, 1, 1, 1, 1,
                TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, OneDimensionalTexture) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture =
            createTexture(getWebGPUDevice(), "a_1D_texture", wgpu::TextureDimension::e1D, 1);
    ASSERT_TRUE(texture);
    expectPanic("1D WebGPU textures can't be imported", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, 1, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, SamplerTypeDoesNotMatchTheTexture) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture =
            createTexture(getWebGPUDevice(), "a_2D_texture", wgpu::TextureDimension::e2D);
    ASSERT_TRUE(texture);
    expectPanic("doesn't match the sampler type", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_3D, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, kSize, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, FormatWithoutFilamentEquivalent) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::TextureDescriptor const descriptor{
        .label = "a_BGRA8Unorm_texture",
        .usage = wgpu::TextureUsage::TextureBinding,
        .dimension = wgpu::TextureDimension::e2D,
        .size = { kSize, kSize, 1 },
        .format = wgpu::TextureFormat::BGRA8Unorm,
        .mipLevelCount = 1,
        .sampleCount = 1,
    };
    wgpu::Texture const texture = getWebGPUDevice().CreateTexture(&descriptor);
    ASSERT_TRUE(texture);
    expectPanic("BGRA8Unorm has no Filament equivalent", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, MissingTextureBinding) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::TextureDescriptor const descriptor{
        .usage = wgpu::TextureUsage::RenderAttachment,
        .size = { kSize, kSize, 1 },
        .format = wgpu::TextureFormat::RGBA8Unorm,
    };
    wgpu::Texture const texture = getWebGPUDevice().CreateTexture(&descriptor);
    ASSERT_TRUE(texture);
    expectPanic("requires TextureBinding usage", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, CombinedDepthStencil) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::TextureDescriptor const descriptor{
        .usage = wgpu::TextureUsage::TextureBinding,
        .size = { kSize, kSize, 1 },
        .format = wgpu::TextureFormat::Depth24PlusStencil8,
    };
    wgpu::Texture const texture = getWebGPUDevice().CreateTexture(&descriptor);
    ASSERT_TRUE(texture);
    expectPanic("combined depth-stencil", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D, 1,
                TextureFormat::DEPTH24_STENCIL8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, MismatchedSampleType) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture =
            createTexture(getWebGPUDevice(), "float_texture", wgpu::TextureDimension::e2D);
    expectPanic("different sample type", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8UI, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, MismatchedSampleCount) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture = createTexture(getWebGPUDevice(), "multisampled_texture",
            wgpu::TextureDimension::e2D, kSize, 1, /* samples = */ 4);
    expectPanic("builder sample count", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, CubemapWithALayerCountNotDivisibleBySix) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture = createTexture(getWebGPUDevice(), "a_2D_array_of_7_layers",
            wgpu::TextureDimension::e2D, kSize, 7);
    ASSERT_TRUE(texture);
    expectPanic("needs 6 layers per cube and square faces", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_CUBEMAP, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, CubemapWithNonSquareFaces) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture = createTexture(getWebGPUDevice(), "a_16x8_2D_array_of_6_layers",
            wgpu::TextureDimension::e2D, kSize / 2, 6);
    ASSERT_TRUE(texture);
    expectPanic("needs 6 layers per cube and square faces", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_CUBEMAP, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, MultisampledTextureAsANon2DType) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture = createTexture(getWebGPUDevice(), "a_multisampled_2D_texture",
            wgpu::TextureDimension::e2D, kSize, 1, /* samples = */ 4);
    ASSERT_TRUE(texture);
    expectPanic("can only be imported as a 2D texture", [&] {
        importTextureNow(handleCarryingAReference(texture), SamplerType::SAMPLER_2D_ARRAY, 1,
                TextureFormat::RGBA8, 4, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

} // namespace test
