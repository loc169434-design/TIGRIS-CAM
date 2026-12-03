package com.loctandev.tigriscam.data.pose

import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.ImageBitmapConfig
import androidx.compose.ui.graphics.colorspace.ColorSpace
import androidx.compose.ui.graphics.colorspace.ColorSpaces
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class DefaultPoseTemplateRepositoryTest {
    @Test
    fun templates_initialLoad_exposesParsedTemplates() {
        val repository = createRepository()

        assertEquals(2, repository.templates.value.size)
        assertEquals("her_standing_hip", repository.templates.value[0].id)
        assertEquals(PoseCategory.HER, repository.templates.value[0].category)
        assertEquals("Đứng nghiêng", repository.templates.value[0].displayName)
        assertEquals("FULL_BODY", repository.templates.value[0].shotScale)
        assertEquals("HALF_BODY", repository.templates.value[1].shotScale)
    }

    @Test
    fun loadOutline_repeatedCalls_returnsCachedImageBitmapWithoutRedecoding() = runTest {
        val decodeCount = AtomicInteger(0)
        val expectedBitmap = FakeImageBitmap(width = 443, height = 1280)
        val repository =
            createRepository(
                ioDispatcher = UnconfinedTestDispatcher(testScheduler),
                onDecode = {
                    decodeCount.incrementAndGet()
                    expectedBitmap
                }
            )

        val first = repository.loadOutline("her_standing_hip")
        val second = repository.loadOutline("her_standing_hip")

        assertSame(expectedBitmap, first)
        assertSame(expectedBitmap, second)
        assertEquals(1, decodeCount.get())
    }

    @Test(expected = IllegalArgumentException::class)
    fun loadOutline_unknownPoseId_throwsIllegalArgumentException() = runTest {
        val repository = createRepository(ioDispatcher = UnconfinedTestDispatcher(testScheduler))
        repository.loadOutline("missing_pose")
    }

    private fun createRepository(
        ioDispatcher: kotlinx.coroutines.CoroutineDispatcher = UnconfinedTestDispatcher(),
        onDecode: () -> ImageBitmap = { FakeImageBitmap(width = 100, height = 100) }
    ): DefaultPoseTemplateRepository {
        val manifestJson =
            """
            [
              {
                "id": "her_standing_hip",
                "category": "HER",
                "display_name_vi": "Đứng nghiêng",
                "asset": "her_standing_hip.png"
              },
              {
                "id": "duo_holding_hands",
                "category": "DUO",
                "shot_scale": "HALF_BODY",
                "display_name_vi": "Nắm tay",
                "asset": "duo_holding_hands.png"
              }
            ]
            """.trimIndent()

        val assetSource =
            object : PoseAssetSource {
                override fun readAssetBytes(assetPath: String): ByteArray = when (assetPath) {
                    DefaultPoseTemplateRepository.MANIFEST_ASSET_PATH ->
                        manifestJson.toByteArray(Charsets.UTF_8)

                    "poses/her_standing_hip.png" -> byteArrayOf(1, 2, 3)

                    "poses/duo_holding_hands.png" -> byteArrayOf(4, 5, 6)

                    else -> error("Unexpected asset read: $assetPath")
                }
            }

        val decoder =
            object : PoseImageDecoder {
                override fun decodeImageBitmap(bytes: ByteArray): ImageBitmap = onDecode()
            }

        return DefaultPoseTemplateRepository(
            assetSource = assetSource,
            imageDecoder = decoder,
            ioDispatcher = ioDispatcher
        )
    }

    private class FakeImageBitmap(
        override val width: Int,
        override val height: Int,
        override val colorSpace: ColorSpace = ColorSpaces.Srgb,
        override val config: ImageBitmapConfig = ImageBitmapConfig.Argb8888,
        override val hasAlpha: Boolean = true
    ) : ImageBitmap {
        override fun prepareToDraw() = Unit

        override fun readPixels(
            buffer: IntArray,
            startX: Int,
            startY: Int,
            width: Int,
            height: Int,
            bufferOffset: Int,
            stride: Int
        ) = Unit
    }
}
