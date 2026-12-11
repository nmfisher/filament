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

/*
 * GPU tests of View::setViewport() when the View renders into a custom RenderTarget.
 *
 * Like RenderingTest, these tests render, so they need a GPU or a software rasterizer (e.g. Mesa's
 * lavapipe, which the CI uses; see test/filament-unit-test/README.md). They use the default
 * backend, unless the FILAMENT_TEST_BACKEND environment variable is set to opengl, vulkan, metal
 * or webgpu.
 *
 * A View whose viewport doesn't start at the origin must be drawn at the viewport's position in
 * the render target, whether post-processing is enabled or not, whether the render target or the
 * View are multi-sampled or not, and whether the View blends into its target (BlendMode::
 * TRANSLUCENT) or not. The render target is cleared to a colour of its own and a red quad covers
 * the central half of the viewport. The test checks six pixels of each viewport: the left quarter,
 * the center and the right quarter of the quad (red), a pixel inside the viewport but outside the
 * quad on each side of it (clear color), and a pixel outside the viewport (clear color).
 */

#include "details/Engine.h"

#include <filament/Camera.h>
#include <filament/Engine.h>
#include <filament/IndexBuffer.h>
#include <filament/Material.h>
#include <filament/MaterialEnums.h>
#include <filament/MaterialInstance.h>
#include <filament/Options.h>
#include <filament/RenderableManager.h>
#include <filament/Renderer.h>
#include <filament/RenderTarget.h>
#include <filament/Scene.h>
#include <filament/Texture.h>
#include <filament/VertexBuffer.h>
#include <filament/View.h>
#include <filament/Viewport.h>

#include <filamat/MaterialBuilder.h>
#include <filamat/Package.h>

#include <backend/DriverEnums.h>
#include <backend/PixelBufferDescriptor.h>

#include <utils/Entity.h>
#include <utils/EntityManager.h>

#include <math/vec3.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ostream>
#include <string>
#include <vector>

using namespace filament;
using namespace filament::math;
using namespace utils;

using backend::PixelBufferDescriptor;
using backend::PixelDataFormat;
using backend::PixelDataType;

namespace {

// The backend to test, see the top of this file.
Engine::Backend getTestBackend() noexcept {
    if (char const* const name = std::getenv("FILAMENT_TEST_BACKEND")) {
        if (!strcmp(name, "opengl")) return Engine::Backend::OPENGL;
        if (!strcmp(name, "vulkan")) return Engine::Backend::VULKAN;
        if (!strcmp(name, "metal")) return Engine::Backend::METAL;
        if (!strcmp(name, "webgpu")) return Engine::Backend::WEBGPU;
    }
    return Engine::Backend::DEFAULT;
}

constexpr uint32_t kSize = 128;         // the render target is kSize x kSize
constexpr uint32_t kViewportSize = 64;  // the View's viewport is kViewportSize x kViewportSize

// A 1x1 quad in the XY plane, centered on the origin and facing +Z. With the orthographic camera
// of the fixture, it covers the central half of the View's viewport.
constexpr float3 kQuadVertices[4] = {
        { -0.5f, -0.5f, 0.0f }, { 0.5f, -0.5f, 0.0f },
        { -0.5f, 0.5f, 0.0f }, { 0.5f, 0.5f, 0.0f } };
constexpr uint16_t kQuadIndices[6] = { 0, 1, 2, 2, 1, 3 };

struct RGBA {
    uint8_t r, g, b, a;

    bool operator==(RGBA const& rhs) const noexcept {
        return r == rhs.r && g == rhs.g && b == rhs.b && a == rhs.a;
    }

    // The quad is unlit and opaque red; after post-processing it's still dominated by red.
    bool isRed() const noexcept { return r >= 0xc0 && r >= g + 0x40 && r >= b + 0x40; }

    // The render target is cleared to opaque blue; after post-processing it's still dominated by
    // blue.
    bool isBlue() const noexcept { return b >= 0xc0 && b >= r + 0x40 && b >= g + 0x40; }
};

std::ostream& operator<<(std::ostream& out, RGBA const& c) {
    return out << "{ " << +c.r << ", " << +c.g << ", " << +c.b << ", " << +c.a << " }";
}

struct ViewportParams {
    bool postProcessing;    // View::setPostProcessingEnabled()
    uint8_t targetSamples;  // RenderTarget::Builder::samples()
    bool viewMsaa;          // View::setMultiSampleAntiAliasingOptions()
    bool translucent;       // View::setBlendMode(TRANSLUCENT)

    // For the test names.
    std::string name() const {
        std::string const pp = postProcessing ? "PostProcessingOn" : "PostProcessingOff";
        std::string const msaa = viewMsaa ? "ViewMsaaOn" : "ViewMsaaOff";
        std::string const blend = translucent ? "Translucent" : "Opaque";
        return pp + "TargetSamples" + std::to_string(targetSamples) + msaa + blend;
    }
};

std::ostream& operator<<(std::ostream& out, ViewportParams const& p) {
    return out << "{ post-processing: " << p.postProcessing << ", target samples: "
               << +p.targetSamples << ", view msaa: " << p.viewMsaa
               << ", translucent: " << p.translucent << " }";
}

} // namespace

class ViewportTest : public testing::TestWithParam<ViewportParams> {
protected:
    Engine* mEngine = nullptr;
    SwapChain* mSwapChain = nullptr;
    Renderer* mRenderer = nullptr;
    Scene* mScene = nullptr;
    Camera* mCamera = nullptr;
    Entity mCameraEntity;
    Entity mQuadEntity;
    VertexBuffer* mVertexBuffer = nullptr;
    IndexBuffer* mIndexBuffer = nullptr;
    Material* mMaterial = nullptr;
    Texture* mTexture = nullptr;
    RenderTarget* mRenderTarget = nullptr;
    View* mView = nullptr;
    bool mMaterialBuilderInitialized = false;

    // The RGBA8 image of the render target, rows from top to bottom.
    std::vector<RGBA> mPixels;

    void SetUp() override {
        ViewportParams const& params = GetParam();

        mEngine = Engine::Builder().backend(getTestBackend()).build();
        if (!mEngine) {
            GTEST_SKIP() << "This backend isn't available";
        }

        mSwapChain = mEngine->createSwapChain(kSize, kSize);
        mRenderer = mEngine->createRenderer();
        // The whole render target is cleared to blue at the beginning of each frame.
        mRenderer->setClearOptions({ .clearColor = { 0.0f, 0.0f, 1.0f, 1.0f }, .clear = true });

        mScene = mEngine->createScene();

        mCameraEntity = EntityManager::get().create();
        mCamera = mEngine->createCamera(mCameraEntity);
        mCamera->setProjection(Camera::Projection::ORTHO, -1.0, 1.0, -1.0, 1.0, 0.1, 10.0);
        mCamera->lookAt({ 0.0f, 0.0f, 5.0f }, { 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f });

        mVertexBuffer = VertexBuffer::Builder()
                .vertexCount(4)
                .bufferCount(1)
                .attribute(VertexAttribute::POSITION, 0, VertexBuffer::AttributeType::FLOAT3)
                .build(*mEngine);
        mVertexBuffer->setBufferAt(*mEngine, 0,
                VertexBuffer::BufferDescriptor(kQuadVertices, sizeof(kQuadVertices)));
        mIndexBuffer = IndexBuffer::Builder()
                .indexCount(6)
                .bufferType(IndexBuffer::IndexType::USHORT)
                .build(*mEngine);
        mIndexBuffer->setBuffer(*mEngine,
                IndexBuffer::BufferDescriptor(kQuadIndices, sizeof(kQuadIndices)));

        mMaterial = buildUnlitMaterial();
        ASSERT_NE(mMaterial, nullptr);

        mQuadEntity = EntityManager::get().create();
        RenderableManager::Builder(1)
                .boundingBox({ { 0.0f, 0.0f, 0.0f }, { 0.5f, 0.5f, 0.1f } })
                .geometry(0, RenderableManager::PrimitiveType::TRIANGLES,
                        mVertexBuffer, mIndexBuffer, 0, 6)
                .material(0, mMaterial->getDefaultInstance())
                .culling(false)
                .castShadows(false)
                .receiveShadows(false)
                .build(*mEngine, mQuadEntity);
        mScene->addEntity(mQuadEntity);

        mTexture = Texture::Builder()
                .width(kSize)
                .height(kSize)
                .levels(1)
                .format(Texture::InternalFormat::RGBA8)
                .usage(Texture::Usage::COLOR_ATTACHMENT | Texture::Usage::SAMPLEABLE |
                        Texture::Usage::BLIT_SRC)
                .build(*mEngine);
        RenderTarget::Builder targetBuilder;
        targetBuilder.texture(RenderTarget::AttachmentPoint::COLOR, mTexture)
                .samples(params.targetSamples);
        mRenderTarget = targetBuilder.build(*mEngine);

        mView = mEngine->createView();
        mView->setViewport({ 0, 0, kViewportSize, kViewportSize });
        mView->setScene(mScene);
        mView->setCamera(mCamera);
        mView->setRenderTarget(mRenderTarget);
        mView->setPostProcessingEnabled(params.postProcessing);
        mView->setAntiAliasing(View::AntiAliasing::NONE);
        mView->setDithering(View::Dithering::NONE);
        mView->setTemporalAntiAliasingOptions({ .enabled = false });
        mView->setDynamicResolutionOptions({ .enabled = false });
        mView->setShadowingEnabled(false);
        mView->setMultiSampleAntiAliasingOptions({ .enabled = params.viewMsaa, .sampleCount = 4 });
        mView->setBlendMode(params.translucent ? View::BlendMode::TRANSLUCENT
                                               : View::BlendMode::OPAQUE);

        mPixels.resize(kSize * kSize);
    }

    void TearDown() override {
        if (!mEngine) {
            return;
        }
        EntityManager& em = EntityManager::get();
        mEngine->destroy(mQuadEntity);
        em.destroy(mQuadEntity);
        mEngine->destroy(mMaterial);
        mEngine->destroy(mView);
        mEngine->destroy(mRenderTarget);
        mEngine->destroy(mTexture);
        mEngine->destroy(mScene);
        mEngine->destroy(mVertexBuffer);
        mEngine->destroy(mIndexBuffer);
        mEngine->destroyCameraComponent(mCameraEntity);
        em.destroy(mCameraEntity);
        mEngine->destroy(mRenderer);
        mEngine->destroy(mSwapChain);
        Engine::destroy(&mEngine);
        if (mMaterialBuilderInitialized) {
            filamat::MaterialBuilder::shutdown();
        }
    }

    // An opaque unlit material that renders solid red.
    Material* buildUnlitMaterial() {
        if (!mMaterialBuilderInitialized) {
            filamat::MaterialBuilder::init();
            mMaterialBuilderInitialized = true;
        }
        using filamat::MaterialBuilder;
        bool const mobile = downcast(mEngine)->getShaderModel() == backend::ShaderModel::MOBILE;
        MaterialBuilder builder;
        builder.name("ViewportTestMaterial")
                .targetApi(filamat::targetApiFromBackend(mEngine->getBackend()))
                .platform(mobile ? MaterialBuilder::Platform::MOBILE
                                 : MaterialBuilder::Platform::DESKTOP)
                .optimization(MaterialBuilder::Optimization::NONE)
                .shading(Shading::UNLIT)
                .blending(BlendingMode::OPAQUE)
                .material(R"(void material(inout MaterialInputs m) {
                    prepareMaterial(m);
                    m.baseColor = vec4(1.0, 0.0, 0.0, 1.0);
                })");
        filamat::Package const package = builder.build(mEngine->getJobSystem());
        if (!package.isValid()) {
            return nullptr;
        }
        return Material::Builder()
                .package(package.getData(), package.getSize())
                .build(*mEngine);
    }

    // Renders one frame of mView into mRenderTarget and reads it back into mPixels.
    void render() {
        for (int attempts = 0; !mRenderer->beginFrame(mSwapChain); attempts++) {
            ASSERT_LT(attempts, 10) << "beginFrame() keeps failing";
            mEngine->flushAndWait();
        }
        mRenderer->render(mView);

        bool ready = false;
        auto const setReady = [](void*, size_t, void* user) { *static_cast<bool*>(user) = true; };
        mRenderer->readPixels(mRenderTarget, 0, 0, kSize, kSize, PixelBufferDescriptor(
                mPixels.data(), mPixels.size() * sizeof(RGBA),
                PixelDataFormat::RGBA, PixelDataType::UBYTE, setReady, &ready));

        mRenderer->endFrame();
        // this is where the readPixels() callback is called
        mEngine->flushAndWait();
        ASSERT_TRUE(ready) << "readPixels() didn't complete";
    }

    // The pixel at column x and row y of the render target, both counted from the target's
    // bottom-left corner, as in Viewport. readPixels() returns the rows from top to bottom, so
    // the row is flipped here.
    RGBA targetPixel(uint32_t const x, uint32_t const y) const {
        EXPECT_LT(x, kSize);
        EXPECT_LT(y, kSize);
        return mPixels[(kSize - 1 - y) * kSize + x];
    }

    // The pixel at column x and row y of the Viewport vp, both counted from the viewport's
    // bottom-left corner.
    RGBA pixel(Viewport const& vp, uint32_t const x, uint32_t const y) const {
        return targetPixel(uint32_t(vp.left) + x, uint32_t(vp.bottom) + y);
    }
};

TEST_P(ViewportTest, QuadIsDrawnInsideTheViewport) {
    ViewportParams const& params = GetParam();

    // A kViewportSize x kViewportSize viewport at three positions of the target: at its origin,
    // in its middle, and at its top-right corner. Each one has a margin on at least two sides.
    for (Viewport const vp : { Viewport{ 0, 0, kViewportSize, kViewportSize },
             Viewport{ 32, 32, kViewportSize, kViewportSize },
             Viewport{ 64, 64, kViewportSize, kViewportSize } }) {
        SCOPED_TRACE(testing::Message() << "viewport { " << vp.left << ", " << vp.bottom << " }, "
                                        << GetParam());

        mView->setViewport(vp);
        ASSERT_NO_FATAL_FAILURE(render());

        // The probes are taken on the viewport's middle row.
        uint32_t const row = kViewportSize / 2;

        // The quad covers the central half of the viewport: [16, 48[ in both directions. Check
        // its left quarter, its center and its right quarter.
        RGBA const quadLeft = pixel(vp, kViewportSize / 4 + 2, row);
        EXPECT_TRUE(quadLeft.isRed())
                << "the left quarter of the quad must be visible, got " << quadLeft;

        RGBA const center = pixel(vp, kViewportSize / 2, row);
        EXPECT_TRUE(center.isRed())
                << "the center of the viewport must show the quad, got " << center;

        RGBA const quadRight = pixel(vp, 3 * kViewportSize / 4 - 3, row);
        EXPECT_TRUE(quadRight.isRed())
                << "the right quarter of the quad must be visible, got " << quadRight;

        // Inside the viewport, but left of the quad: the clear color.
        RGBA const insideLeft = pixel(vp, 4, row);
        EXPECT_TRUE(insideLeft.isBlue())
                << "inside the viewport, left of the quad, the clear color is expected, got "
                << insideLeft;

        // Inside the viewport, but right of the quad: the clear color. A wrong scissor clips the
        // quad and nothing more: it only removes the pixels left of the viewport's offset inside
        // the intermediate buffer the color pass renders into, it doesn't translate the geometry,
        // so this pixel stays clear.
        RGBA const insideRight = pixel(vp, kViewportSize - 4, row);
        EXPECT_TRUE(insideRight.isBlue())
                << "inside the viewport, right of the quad, the clear color is expected, got "
                << insideRight;

        // Outside the viewport: the target keeps the color it was cleared to. The probe is taken
        // at the center of the margin between the viewport and the target's edge, on the left of
        // the viewport and below it where there is a margin, otherwise on its right and above.
        uint32_t const outsideX = vp.left ? uint32_t(vp.left) / 2
                                          : uint32_t(vp.left) + kViewportSize + kViewportSize / 2;
        uint32_t const outsideY = vp.bottom ? uint32_t(vp.bottom) / 2
                                            : uint32_t(vp.bottom) + kViewportSize + kViewportSize / 2;
        RGBA const outside = targetPixel(outsideX, outsideY);
        EXPECT_TRUE(outside.isBlue())
                << "outside the viewport, the original color is expected, got " << outside;
    }

    // All the assertions above must have been made with the requested configuration.
    EXPECT_EQ(mView->isPostProcessingEnabled(), params.postProcessing);
    EXPECT_EQ(mView->getMultiSampleAntiAliasingOptions().enabled, params.viewMsaa);
    EXPECT_EQ(mView->getBlendMode(),
            params.translucent ? View::BlendMode::TRANSLUCENT : View::BlendMode::OPAQUE);
}

INSTANTIATE_TEST_SUITE_P(Viewport, ViewportTest, testing::Values(
        // clang-format off
        ViewportParams{ false, 1, false, false },
        ViewportParams{ false, 4, false, false },
        ViewportParams{ false, 1, true,  false },
        ViewportParams{ false, 4, true,  false },
        ViewportParams{ false, 1, false, true },
        ViewportParams{ false, 4, false, true },
        ViewportParams{ false, 1, true,  true },
        ViewportParams{ false, 4, true,  true },
        ViewportParams{ true,  1, false, false },
        ViewportParams{ true,  4, false, false },
        ViewportParams{ true,  1, true,  false },
        ViewportParams{ true,  4, true,  false },
        ViewportParams{ true,  1, false, true },
        ViewportParams{ true,  4, false, true },
        ViewportParams{ true,  1, true,  true },
        ViewportParams{ true,  4, true,  true }
        // clang-format on
), [](testing::TestParamInfo<ViewportTest::ParamType> const& info) {
    return info.param.name();
});
