/*
 * Copyright (C) 2019 The Android Open Source Project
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

#include <filament/Camera.h>
#include <filament/Engine.h>
#include <filament/IndexBuffer.h>
#include <filament/Material.h>
#include <filament/MaterialInstance.h>
#include <filament/RenderableManager.h>
#include <filament/Renderer.h>
#include <filament/RenderTarget.h>
#include <filament/Scene.h>
#include <filament/Skybox.h>
#include <filament/Texture.h>
#include <filament/TextureSampler.h>
#include <filament/VertexBuffer.h>
#include <filament/View.h>
#include <filament/Viewport.h>

#include <filamat/MaterialBuilder.h>
#include <filamat/Package.h>

#include <backend/PixelBufferDescriptor.h>

#include <utils/EntityManager.h>

#include <gtest/gtest.h>

#include <array>

using namespace filament;
using namespace backend;

class RenderingTest : public testing::Test {
protected:
    Engine* mEngine = nullptr;
    SwapChain* mSurface = nullptr;
    Renderer* mRenderer = nullptr;
    View* mView = nullptr;
    Skybox* mSkybox = nullptr;
    Scene* mScene = nullptr;
    Camera* mCamera = nullptr;
    utils::Entity mCameraEntity;

    using closure_t = std::function<void(uint8_t const* rgba, uint32_t width, uint32_t height)>;

    void SetUp() override {
        mEngine = Engine::create();
        mSurface = mEngine->createSwapChain(16, 16);
        mRenderer = mEngine->createRenderer();

        mScene = mEngine->createScene();

        mCameraEntity = utils::EntityManager::get().create();
        mCamera = mEngine->createCamera(mCameraEntity);

        mView = mEngine->createView();
        mView->setViewport({0, 0, 16, 16});
        mView->setScene(mScene);
        mView->setCamera(mCamera);
        mView->setPostProcessingEnabled(false);

        mSkybox = Skybox::Builder().build(*mEngine);
        mScene->setSkybox(mSkybox);
    }

    void TearDown() override {
        mEngine->destroyCameraComponent(mCameraEntity);
        utils::EntityManager::get().destroy(mCameraEntity);

        mEngine->destroy(mScene);
        mEngine->destroy(mView);
        mEngine->destroy(mSkybox);
        mEngine->destroy(mRenderer);
        mEngine->destroy(mSurface);
        Engine::destroy(&mEngine);
    }

    void runTest(closure_t closure) {
        auto* user = new closure_t(std::move(closure));

        size_t size = 16 * 16 * 4;
        void* buffer = malloc(size);
        memset(buffer, 0, size);
        PixelBufferDescriptor pd(buffer, size,
                PixelDataFormat::RGBA, PixelDataType::UBYTE,
                callback, user);

        Renderer* pRenderer = mRenderer;
        pRenderer->beginFrame(mSurface);
        pRenderer->render(mView);
        pRenderer->readPixels(0, 0, 16, 16, std::move(pd));
        pRenderer->endFrame();

        // Note: this is where the runTest() callback will be called.
        mEngine->flushAndWait();
    }

private:
    static void callback(void* buffer, size_t size, void* user) {
        closure_t* closure = (closure_t *)user;
        uint8_t const* rgba = (uint8_t const*)buffer;
        (*closure)(rgba, 16, 16);
        delete closure;
        ::free(buffer);
    }
};

TEST_F(RenderingTest, ClearRed) {
    mSkybox->setColor({ 1.0f, 0.0f, 0.0f, 1.0f });
    mView->setDithering(View::Dithering::NONE);
    bool callbackCalled = false;
    runTest([this, &callbackCalled](uint8_t const* rgba, uint32_t width, uint32_t height) {
        EXPECT_EQ(rgba[0], 0xff);
        EXPECT_EQ(rgba[1], 0);
        EXPECT_EQ(rgba[2], 0);
        EXPECT_EQ(rgba[3], 0xff);
        callbackCalled = true;
    });
    EXPECT_TRUE(callbackCalled);
}

TEST_F(RenderingTest, ClearGreen) {
    mSkybox->setColor({ 0.0f, 1.0f, 0.0f, 1.0f });
    mView->setDithering(View::Dithering::NONE);
    bool callbackCalled = false;
    runTest([this, &callbackCalled](uint8_t const* rgba, uint32_t width, uint32_t height) {
        EXPECT_EQ(rgba[0], 0);
        EXPECT_EQ(rgba[1], 0xff);
        EXPECT_EQ(rgba[2], 0);
        EXPECT_EQ(rgba[3], 0xff);
        callbackCalled = true;
    });
    EXPECT_TRUE(callbackCalled);
}

TEST_F(RenderingTest, VisibleRenderableCount) {
    EXPECT_EQ(mView->getVisibleRenderableCount(), -1);

    View* viewB = mEngine->createView();
    viewB->setViewport({0, 0, 16, 16});
    viewB->setScene(mScene);
    viewB->setCamera(mCamera);
    viewB->setPostProcessingEnabled(false);

    EXPECT_EQ(viewB->getVisibleRenderableCount(), -1);

    bool callbackCalled = false;
    runTest([this, viewB, &callbackCalled](uint8_t const*, uint32_t, uint32_t) {
        EXPECT_EQ(mView->getVisibleRenderableCount(), 1);
        EXPECT_EQ(viewB->getVisibleRenderableCount(), -1);
        callbackCalled = true;
    });
    EXPECT_TRUE(callbackCalled);

    mView->setScene(nullptr);
    EXPECT_EQ(mView->getVisibleRenderableCount(), -1);

    mEngine->destroy(viewB);
}

TEST_F(RenderingTest, SampleableDepthAfterFinalBlit) {
    using Point = RenderTarget::AttachmentPoint;
    using Usage = Texture::Usage;
    using Mode = View::BlendMode;
    using filamat::MaterialBuilder;

    if (mEngine->getActiveFeatureLevel() == Engine::FeatureLevel::FEATURE_LEVEL_0) {
        GTEST_SKIP() << "Depth blitting requires feature level 1";
    }

    // Draw a plane with eye distance increasing from 2 to 6 across the viewport.
    constexpr float vertices[] = { -1, -1, -2, 1, -1, -6, 1, 1, -6, -1, 1, -2 };
    constexpr uint16_t indices[] = { 0, 1, 2, 0, 2, 3 };
    auto* vb = VertexBuffer::Builder().vertexCount(4).bufferCount(1)
            .attribute(VertexAttribute::POSITION, 0, VertexBuffer::AttributeType::FLOAT3)
            .build(*mEngine);
    vb->setBufferAt(*mEngine, 0, { vertices, sizeof(vertices) });
    auto* ib = IndexBuffer::Builder().indexCount(6).bufferType(IndexBuffer::IndexType::USHORT)
            .build(*mEngine);
    ib->setBuffer(*mEngine, { indices, sizeof(indices) });

    auto* color = Texture::Builder().width(16).height(16).format(Texture::InternalFormat::RGBA8)
            .usage(Usage::COLOR_ATTACHMENT | Usage::SAMPLEABLE).build(*mEngine);
    auto* depth = Texture::Builder().width(16).height(16).format(Texture::InternalFormat::DEPTH32F)
            .usage(Usage::DEPTH_ATTACHMENT | Usage::SAMPLEABLE).build(*mEngine);
    auto* target = RenderTarget::Builder().texture(Point::COLOR, color).texture(Point::DEPTH, depth)
            .build(*mEngine);
    mView->setRenderTarget(target);
    mScene->setSkybox(nullptr);

    // Sample both attachments in a second view in the same frame. Green confirms the readout
    // ran and blue checks that the default material's gray survived the blit.
    MaterialBuilder::init();
    MaterialBuilder builder;
    builder.name("ReadDepth")
            .targetApi(filamat::targetApiFromBackend(mEngine->getBackend()))
            .platform(MaterialBuilder::Platform::ALL)
            .optimization(MaterialBuilder::Optimization::NONE)
            .shading(Shading::UNLIT)
            .parameter("color", MaterialBuilder::SamplerType::SAMPLER_2D)
            .parameter("depth", MaterialBuilder::SamplerType::SAMPLER_2D,
                    MaterialBuilder::SamplerFormat::FLOAT,
                    MaterialBuilder::ParameterPrecision::HIGH, false)
            .material(R"(
                void material(inout MaterialInputs m) {
                    prepareMaterial(m);
                    vec2 uv = uvToRenderTargetUV(getNormalizedViewportCoord().xy);
                    float z = textureLod(materialParams_depth, uv, 0.0).r;
                    m.baseColor = vec4(z, 1.0, textureLod(materialParams_color, uv, 0.0).r, 1.0);
                }
            )");
    filamat::Package const package = builder.build(mEngine->getJobSystem());
    MaterialBuilder::shutdown();
    ASSERT_TRUE(package.isValid());
    auto* material = Material::Builder()
            .package(package.getData(), package.getSize()).build(*mEngine);
    auto* instance = material->createInstance();
    TextureSampler const sampler(TextureSampler::MagFilter::NEAREST);
    instance->setParameter("depth", depth, sampler);
    instance->setParameter("color", color, sampler);
    auto* readScene = mEngine->createScene();
    auto* readView = mEngine->createView();
    readView->setScene(readScene);
    readView->setCamera(mCamera);
    readView->setViewport({ 0, 0, 16, 16 });
    readView->setPostProcessingEnabled(false);

    auto& em = utils::EntityManager::get();
    auto const plane = em.create();
    auto const readout = em.create();
    RenderableManager::Builder quad(1);
    quad.boundingBox({ { 0, 0, -4 }, { 1, 1, 2 } })
            .geometry(0, RenderableManager::PrimitiveType::TRIANGLES, vb, ib);
    quad.build(*mEngine, plane);
    quad.material(0, instance).build(*mEngine, readout);
    mScene->addEntity(plane);
    readScene->addEntity(readout);

    double far = 8.0;
    for (auto mode : { Mode::OPAQUE, Mode::TRANSLUCENT }) {
        for (bool msaa : { false, true }) {
            SCOPED_TRACE(testing::Message() << "translucent=" << (mode == Mode::TRANSLUCENT)
                    << " msaa=" << msaa);
            // Change the projection so that retaining a previous frame's depth also fails.
            far += 2.0;
            mCamera->setProjection(Camera::Projection::ORTHO, -1, 1, -1, 1, 0.1, far);
            mView->setBlendMode(mode);
            mView->setMultiSampleAntiAliasingOptions({ msaa, 4, false });

            std::array<uint8_t, 16 * 16 * 4> pixels{};
            ASSERT_TRUE(mRenderer->beginFrame(mSurface));
            mRenderer->render(mView);
            mRenderer->render(readView);
            mRenderer->readPixels(0, 0, 16, 16, { pixels.data(), pixels.size(),
                    PixelDataFormat::RGBA, PixelDataType::UBYTE });
            mRenderer->endFrame();
            mEngine->flushAndWait();

            for (int x : { 2, 13 }) {
                int const i = (8 * 16 + x) * 4;
                double const distance = 2.0 + 4.0 * (x + 0.5) / 16.0;
                EXPECT_EQ(pixels[i + 1], 255);
                EXPECT_NEAR(pixels[i + 2], 204, 2);
                // Allow one subpixel sample offset for MSAA and 8-bit quantization.
                EXPECT_NEAR(pixels[i] / 255.0, (far - distance) / (far - 0.1), 0.02);
            }
        }
    }

    mScene->remove(plane);
    mEngine->destroy(readView);
    mEngine->destroy(readScene);
    for (auto entity : { plane, readout }) {
        mEngine->destroy(entity);
        em.destroy(entity);
    }
    mEngine->destroy(instance);
    mEngine->destroy(material);
    mEngine->destroy(vb);
    mEngine->destroy(ib);
    mView->setRenderTarget(nullptr);
    mEngine->destroy(target);
    mEngine->destroy(depth);
    mEngine->destroy(color);
}
