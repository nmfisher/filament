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
#include "webgpu/WebGPUTextureHelpers.h"

#include <backend/DriverEnums.h>
#include <backend/Handle.h>

#include <gtest/gtest.h>
#include <webgpu/webgpu_cpp.h>

#include <utils/Panic.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ostream>
#include <string>
#include <thread>
#include <vector>

// Tests of Driver::importTexture() on the WebGPU backend: a texture that was created on the
// engine's own WebGPU device, as another renderer sharing the device would, is imported and then
// sampled by Filament.
//
// The texture is kSize x kSize and each of its columns has its own color, so that every pixel of
// the result tells which texel was sampled. Since a column has a single color, the result doesn't
// depend on the vertical orientation, which differs between backends.

namespace test {

using namespace filament;
using namespace filament::backend;

// The tests' access to the driver's private parts: its device, which imported textures must be
// created on.
struct WebGPUImportTextureTestPeer {
    static wgpu::Device const& device(WebGPUDriver const& driver) noexcept {
        return driver.mDevice;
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

constexpr uint32_t kSize = 16;   // of the imported texture and of the render target sampling it
constexpr uint8_t kGreen = 0x40; // the green and blue of every texel
constexpr uint8_t kBlue = 0x80;

struct RGBA {
    uint8_t r, g, b, a;

    bool operator==(RGBA const&) const = default;
};

std::ostream& operator<<(std::ostream& out, RGBA const& c) {
    return out << "{ " << +c.r << ", " << +c.g << ", " << +c.b << ", " << +c.a << " }";
}

// The color of column x of the imported texture: the red channel is the column index, scaled.
constexpr RGBA columnColor(uint32_t const x) {
    return { uint8_t(x * (256 / kSize)), kGreen, kBlue, 0xff };
}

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

std::string const kTexturedFragmentShader = R"(#version 450 core
precision mediump int; precision highp float;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 fragColor;

layout(binding = 0, set = 0) uniform sampler2D test_tex;

void main() {
    fragColor = textureLod(test_tex, uv, 0.0);
})";

void signalCallback(void* const user, AsyncCallStatus const status) {
    EXPECT_EQ(status, AsyncCallStatus::COMPLETED);
    *static_cast<bool*>(user) = true;
}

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

TEST(ToFilamentTextureFormat, PicksTheFirstFilamentFormatOfAGroup) {
    // RGB8 and RGBA8 are both RGBA8Unorm, and RGB16F and RGBA16F are both RGBA16Float: the first
    // one of each group is the one picked, so that the result is stable.
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::RGBA8Unorm), TextureFormat::RGB8);
    EXPECT_EQ(toFilamentTextureFormat(wgpu::TextureFormat::RGBA16Float), TextureFormat::RGB16F);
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

    // A kSize x kSize RGBA8 texture on the device, that can be sampled and written to.
    wgpu::Texture createTexture(wgpu::Device const& device, char const* const label,
            wgpu::TextureDimension const dimension, uint32_t const height) const {
        wgpu::TextureDescriptor const descriptor{
            .label = label,
            .usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst,
            .dimension = dimension,
            .size = { kSize, height, 1 },
            .format = wgpu::TextureFormat::RGBA8Unorm,
            .mipLevelCount = 1,
            .sampleCount = 1,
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

    // Renders a full-screen triangle that samples `texture` into a kSize x kSize render target,
    // reads it back, and checks every pixel against columnColor().
    void expectSampledColumnColors(Handle<HwTexture> const texture) {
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
            SamplerType::SAMPLER_2D, SamplerFormat::FLOAT, Precision::HIGH, false };
        Shader const shader(api, *mCleanup,
                ShaderConfig{ .vertexShader = kTexturedVertexShader,
                    .fragmentShader = kTexturedFragmentShader,
                    .uniforms = {
                        { "test_tex", DescriptorType::SAMPLER_2D_FLOAT, samplerInfo } } });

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

        // Every pixel must show the color of its column: the written color is what was sampled.
        void* const buffer = calloc(kSize * kSize, sizeof(RGBA));
        PixelBufferDescriptor descriptor(
                buffer, kSize * kSize * sizeof(RGBA), PixelDataFormat::RGBA, PixelDataType::UBYTE,
                [](void* const b, size_t const size, void*) {
                    RGBA const* const pixels = static_cast<RGBA const*>(b);
                    for (size_t i = 0; i < size / sizeof(RGBA); i++) {
                        uint32_t const x = i % kSize;
                        RGBA const expected = columnColor(x);
                        RGBA const actual = pixels[i];
                        EXPECT_EQ(actual, expected) << "pixel " << i << " (column " << x << ")";
                    }
                    free(b);
                },
                nullptr);
        api.readPixels(renderTarget, 0, 0, kSize, kSize, std::move(descriptor));

        api.commit(swapChain);
        api.endFrame(0);
        flushAndWait();
    }
};

TEST_F(WebGPUImportTexture, ImportedTextureIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "texture_imported_by_the_test",
            wgpu::TextureDimension::e2D, kSize);
    fillColumnColors(device, external);

    auto& api = getDriverApi();
    Handle<HwTexture> const imported = addCleanup(
            api.importTexture(reinterpret_cast<intptr_t>(external.Get()), SamplerType::SAMPLER_2D,
                    1, TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE));

    expectSampledColumnColors(imported);
}

TEST_F(WebGPUImportTexture, ImportedTextureAsyncIsSampled) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");

    wgpu::Device const& device = getWebGPUDevice();
    wgpu::Texture const external = createTexture(device, "texture_imported_by_the_test",
            wgpu::TextureDimension::e2D, kSize);
    fillColumnColors(device, external);

    // The parameters deliberately disagree with the texture: the backend must trust the texture
    // (and warn), which the sampled result shows.
    auto& api = getDriverApi();
    bool imported = false;
    Handle<HwTexture> const handle =
            addCleanup(api.importTextureAsync(reinterpret_cast<intptr_t>(external.Get()),
                    SamplerType::SAMPLER_2D, 1, TextureFormat::RGB8, 1, 4, 4, 1,
                    TextureUsage::SAMPLEABLE, nullptr, signalCallback, &imported));

    // The completion callback is fired by the driver's async job queue, which this backend only
    // makes progress on at a frame boundary, like a Renderer does every frame.
    for (int attempts = 0; !imported && attempts < 1000; attempts++) {
        api.skipFrame(SkipFrameFlags::NONE);
        flushAndWait();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(imported) << "importTextureAsync() didn't complete";

    expectSampledColumnColors(handle);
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
            EXPECT_THAT(e.what(), testing::HasSubstr(message));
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
        importTextureNow(reinterpret_cast<intptr_t>(texture.Get()), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, 1, 1, TextureUsage::SAMPLEABLE);
    });
}

TEST_F(WebGPUImportTextureRefusalTest, SamplerTypeDoesNotMatchTheTexture) {
    SKIP_IF_NOT(Backend::WEBGPU, "imports a WebGPU texture");
    wgpu::Texture const texture =
            createTexture(getWebGPUDevice(), "a_2D_texture", wgpu::TextureDimension::e2D, kSize);
    ASSERT_TRUE(texture);
    expectPanic("doesn't match the sampler type", [&] {
        importTextureNow(reinterpret_cast<intptr_t>(texture.Get()), SamplerType::SAMPLER_3D, 1,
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
        importTextureNow(reinterpret_cast<intptr_t>(texture.Get()), SamplerType::SAMPLER_2D, 1,
                TextureFormat::RGBA8, 1, kSize, kSize, 1, TextureUsage::SAMPLEABLE);
    });
}

} // namespace test
