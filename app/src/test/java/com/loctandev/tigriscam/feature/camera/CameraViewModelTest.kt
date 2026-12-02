package com.loctandev.tigriscam.feature.camera

import android.graphics.Bitmap
import android.net.Uri
import android.view.Display
import androidx.camera.core.CameraControl
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.ImageBitmapConfig
import androidx.compose.ui.graphics.colorspace.ColorSpace
import androidx.compose.ui.graphics.colorspace.ColorSpaces
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.SavedStateHandle
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.camera.CameraControlState
import com.loctandev.tigriscam.camera.CameraFlashMode
import com.loctandev.tigriscam.camera.CameraLensFacing
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.camera.TigrisCameraController
import com.loctandev.tigriscam.capture.SavedPhotoResult
import com.loctandev.tigriscam.data.filter.FilterPack
import com.loctandev.tigriscam.data.filter.FilterParams
import com.loctandev.tigriscam.data.filter.FilterRepository
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.data.pose.PoseTemplate
import com.loctandev.tigriscam.data.pose.PoseTemplateRepository
import com.loctandev.tigriscam.gl.CameraGlRenderer
import com.loctandev.tigriscam.gl.LutRenderParams
import com.loctandev.tigriscam.ui.theme.AtelierAccent
import com.loctandev.tigriscam.ui.theme.AtelierSurfaceStyle
import com.loctandev.tigriscam.ui.theme.AtelierThemeConfig
import com.loctandev.tigriscam.ui.theme.AtelierThemeRepository
import com.loctandev.tigriscam.ui.theme.GridOverlayStyle
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import sun.misc.Unsafe

@OptIn(ExperimentalCoroutinesApi::class)
class CameraViewModelTest {

    private val testDispatcher = StandardTestDispatcher()

    private val originalPack = FilterPack(
        id = "original",
        displayName = "Gốc",
        sceneTags = listOf("neutral"),
        defaultParams = FilterParams(
            lutIntensity = 1.0f,
            skinProtect = 0.0f,
            halation = 0.0f,
            grain = 0.0f,
            vignette = 0.0f
        )
    )

    private val tigerGoldPack = FilterPack(
        id = "tiger_gold_200",
        displayName = "Tiger Gold 200",
        sceneTags = listOf("golden_hour"),
        defaultParams = FilterParams(
            lutIntensity = 0.85f,
            skinProtect = 0.75f,
            halation = 0.22f,
            grain = 0.28f,
            vignette = 0.25f
        )
    )

    private val standingPose = PoseTemplate(
        id = "her_standing_hip",
        category = PoseCategory.HER,
        displayName = "Đứng nghiêng",
        assetPath = "poses/her_standing_hip.png"
    )

    private val sittingPose = PoseTemplate(
        id = "him_sitting_steps",
        category = PoseCategory.HIM,
        displayName = "Ngồi bậc thềm",
        assetPath = "poses/him_sitting_steps.png"
    )

    @Before
    fun setUp() {
        Dispatchers.setMain(testDispatcher)
    }

    @After
    fun tearDown() {
        Dispatchers.resetMain()
    }

    @Test
    fun init_whenPacksAvailable_appliesDefaultLutAndParams() = runTest {
        val fakeFilterRepo = FakeFilterRepository(listOf(originalPack, tigerGoldPack))
        val fakePoseRepo = FakePoseTemplateRepository(listOf(standingPose, sittingPose))
        val fakeThemeRepo = FakeAtelierThemeRepository()
        val fakeController = FakeTigrisCameraController()
        val savedStateHandle = SavedStateHandle()

        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            filterRepository = fakeFilterRepo,
            poseTemplateRepository = fakePoseRepo,
            themeRepository = fakeThemeRepo,
            cameraController = fakeController
        )
        advanceUntilIdle()

        assertEquals(CameraBottomMode.POSE, viewModel.uiState.value.bottomMode)
        assertEquals("original", viewModel.uiState.value.selectedPackId)
        assertEquals("Gốc", viewModel.uiState.value.activePackDisplayName)
        assertEquals(listOf("original"), fakeFilterRepo.loadedPackIds)
        assertEquals("original", fakeController.lastSetLutPackId)
        assertEquals(
            LutRenderParams(lutIntensity = 1.0f),
            fakeController.lastSetLutParams
        )
        assertEquals(2, viewModel.uiState.value.poseThumbnails.size)
    }

    @Test
    fun selectPose_withValidPoseAndNull_updatesOutlineAndSavedState() = runTest {
        val fakePoseRepo = FakePoseTemplateRepository(listOf(standingPose, sittingPose))
        val savedStateHandle = SavedStateHandle()
        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            poseTemplateRepository = fakePoseRepo
        )
        advanceUntilIdle()

        assertNull(viewModel.uiState.value.selectedPoseId)
        assertNull(viewModel.uiState.value.selectedPoseOutline)

        viewModel.handleIntent(CameraIntent.SelectPose("her_standing_hip"))
        advanceUntilIdle()

        assertEquals("her_standing_hip", viewModel.uiState.value.selectedPoseId)
        assertSame(
            fakePoseRepo.outlineFor("her_standing_hip"),
            viewModel.uiState.value.selectedPoseOutline
        )
        assertEquals(
            "her_standing_hip",
            savedStateHandle.get<String>(CameraViewModel.KEY_SELECTED_POSE_ID)
        )

        viewModel.handleIntent(CameraIntent.SelectPose(null))
        advanceUntilIdle()

        assertNull(viewModel.uiState.value.selectedPoseId)
        assertNull(viewModel.uiState.value.selectedPoseOutline)
        assertNull(savedStateHandle.get<String>(CameraViewModel.KEY_SELECTED_POSE_ID))
    }

    @Test
    fun selectBottomMode_filterAndPose_persistsSavedState() = runTest {
        val savedStateHandle = SavedStateHandle()
        val viewModel = createViewModel(savedStateHandle = savedStateHandle)
        advanceUntilIdle()

        viewModel.handleIntent(CameraIntent.SelectBottomMode(CameraBottomMode.FILTER))
        assertEquals(CameraBottomMode.FILTER, viewModel.uiState.value.bottomMode)
        assertEquals(
            CameraBottomMode.FILTER.name,
            savedStateHandle.get<String>(CameraViewModel.KEY_BOTTOM_MODE)
        )

        viewModel.handleIntent(CameraIntent.SelectBottomMode(CameraBottomMode.POSE))
        assertEquals(CameraBottomMode.POSE, viewModel.uiState.value.bottomMode)
        assertEquals(
            CameraBottomMode.POSE.name,
            savedStateHandle.get<String>(CameraViewModel.KEY_BOTTOM_MODE)
        )
    }

    @Test
    fun toggleGrid_whenToggledTwice_switchesBetweenNoneAndRuleOfThirds() = runTest {
        val fakeThemeRepo = FakeAtelierThemeRepository()
        val viewModel = createViewModel(themeRepository = fakeThemeRepo)
        advanceUntilIdle()

        assertTrue(viewModel.uiState.value.isGridVisible)
        assertEquals(
            GridOverlayStyle.RULE_OF_THIRDS,
            viewModel.uiState.value.themeConfig.gridOverlayStyle
        )

        viewModel.handleIntent(CameraIntent.ToggleGrid)
        advanceUntilIdle()

        assertFalse(viewModel.uiState.value.isGridVisible)
        assertEquals(
            GridOverlayStyle.NONE,
            viewModel.uiState.value.themeConfig.gridOverlayStyle
        )

        viewModel.handleIntent(CameraIntent.ToggleGrid)
        advanceUntilIdle()

        assertTrue(viewModel.uiState.value.isGridVisible)
        assertEquals(
            GridOverlayStyle.RULE_OF_THIRDS,
            viewModel.uiState.value.themeConfig.gridOverlayStyle
        )
    }

    @Test
    fun updateSensorAngles_withinAndBeyondThreshold_updatesIsLevel() = runTest {
        val viewModel = createViewModel()
        advanceUntilIdle()

        assertFalse(viewModel.uiState.value.isLevel)

        viewModel.handleIntent(
            CameraIntent.UpdateSensorAngles(pitchDegrees = 12f, rollDegrees = 1.5f)
        )
        assertTrue(viewModel.uiState.value.isLevel)

        viewModel.handleIntent(
            CameraIntent.UpdateSensorAngles(pitchDegrees = 0f, rollDegrees = -3.5f)
        )
        assertFalse(viewModel.uiState.value.isLevel)

        viewModel.handleIntent(
            CameraIntent.UpdateSensorAngles(
                pitchDegrees = 0f,
                rollDegrees = 0f,
                isAvailable = false
            )
        )
        assertFalse(viewModel.uiState.value.isLevel)
    }

    @Test
    fun cameraErrors_operationCanceledAndCameraClosed_areSuppressed() = runTest {
        val fakeController = FakeTigrisCameraController()
        val viewModel = createViewModel(cameraController = fakeController)
        advanceUntilIdle()

        fakeController.emitControllerError("Camera is closed")
        runCurrent()
        assertNull(viewModel.uiState.value.toast)

        fakeController.emitControllerError(
            "androidx.camera.core.CameraControl\$OperationCanceledException: Cancelled"
        )
        runCurrent()
        assertNull(viewModel.uiState.value.toast)

        fakeController.nextCaptureResult =
            Result.failure(CameraControl.OperationCanceledException("Cancelled"))
        viewModel.handleIntent(CameraIntent.CapturePhoto)
        runCurrent()
        assertNull(viewModel.uiState.value.toast)

        fakeController.nextCaptureResult = Result.failure(
            IllegalStateException(
                "Capture wrapped",
                CameraControl.OperationCanceledException("Inner cancel")
            )
        )
        viewModel.handleIntent(CameraIntent.CapturePhoto)
        runCurrent()
        assertNull(viewModel.uiState.value.toast)

        fakeController.nextCaptureResult = Result.failure(IllegalStateException("Camera is closed"))
        viewModel.handleIntent(CameraIntent.CapturePhoto)
        runCurrent()
        assertNull(viewModel.uiState.value.toast)
    }

    @Test
    fun cameraErrors_realFailures_mapToFriendlyVietnameseAndAutoClear() = runTest {
        val fakeController = FakeTigrisCameraController()
        val viewModel = createViewModel(cameraController = fakeController)
        advanceUntilIdle()

        fakeController.emitControllerError("CameraDevice state ERROR_CAMERA_IN_USE")
        runCurrent()

        val cameraToast = viewModel.uiState.value.toast
        assertNotNull(cameraToast)
        assertEquals(CameraViewModel.ERROR_OPEN_CAMERA, cameraToast?.message)
        assertTrue(cameraToast?.isProblem == true)

        advanceTimeBy(CameraViewModel.TOAST_AUTO_CLEAR_MS)
        runCurrent()
        assertNull(viewModel.uiState.value.toast)

        fakeController.nextCaptureResult = Result.failure(IllegalStateException("Disk full"))
        viewModel.handleIntent(CameraIntent.CapturePhoto)
        runCurrent()

        val captureToast = viewModel.uiState.value.toast
        assertNotNull(captureToast)
        assertEquals(CameraViewModel.ERROR_SAVE_PHOTO, captureToast?.message)
        assertTrue(captureToast?.isProblem == true)

        advanceTimeBy(CameraViewModel.TOAST_AUTO_CLEAR_MS)
        runCurrent()
        assertNull(viewModel.uiState.value.toast)
    }

    @Test
    fun selectFilter_withValidPack_loadsLutAndPersistsSavedState() = runTest {
        val fakeFilterRepo = FakeFilterRepository(listOf(originalPack, tigerGoldPack))
        val fakeController = FakeTigrisCameraController()
        val savedStateHandle = SavedStateHandle()
        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            filterRepository = fakeFilterRepo,
            cameraController = fakeController
        )
        advanceUntilIdle()

        viewModel.handleIntent(CameraIntent.SelectFilter("tiger_gold_200"))
        advanceUntilIdle()

        assertEquals("tiger_gold_200", viewModel.uiState.value.selectedPackId)
        assertEquals("Tiger Gold 200", viewModel.uiState.value.activePackDisplayName)
        assertEquals("tiger_gold_200", fakeController.lastSetLutPackId)
        assertEquals(
            LutRenderParams(
                lutIntensity = 0.85f,
                skinProtect = 0.75f,
                halation = 0.22f,
                grain = 0.28f,
                vignette = 0.25f
            ),
            fakeController.lastSetLutParams
        )
        assertEquals(
            "tiger_gold_200",
            savedStateHandle.get<String>(CameraViewModel.KEY_SELECTED_PACK_ID)
        )
    }

    @Test
    fun setEv_withArbitraryValue_snapsDetentAndUpdatesController() = runTest {
        val fakeController = FakeTigrisCameraController()
        val savedStateHandle = SavedStateHandle()
        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            cameraController = fakeController
        )
        advanceUntilIdle()

        viewModel.handleIntent(CameraIntent.SetEv(1.24f))

        assertEquals(1.2f, viewModel.uiState.value.evValue, 0.001f)
        assertEquals(1.2f, fakeController.lastExposureEv ?: 0f, 0.001f)
        assertEquals(
            1.2f,
            savedStateHandle.get<Float>(CameraViewModel.KEY_EV_VALUE) ?: 0f,
            0.001f
        )
    }

    @Test
    fun switchLensCycleFlashAndZoom_updatesControllerAndSavedState() = runTest {
        val fakeController = FakeTigrisCameraController()
        val savedStateHandle = SavedStateHandle()
        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            cameraController = fakeController
        )
        advanceUntilIdle()

        viewModel.handleIntent(CameraIntent.SwitchLens)
        viewModel.handleIntent(CameraIntent.CycleFlash)
        viewModel.handleIntent(CameraIntent.SelectZoomPreset(CameraZoomPreset.TELEPHOTO))
        advanceUntilIdle()

        assertEquals(CameraLensFacing.FRONT, viewModel.uiState.value.lensFacing)
        assertEquals(CameraFlashMode.AUTO, viewModel.uiState.value.flashMode)
        assertEquals(CameraZoomPreset.TELEPHOTO, viewModel.uiState.value.zoomPreset)
        assertEquals(2.0f, viewModel.uiState.value.zoomRatio, 0.001f)
        assertEquals("FRONT", savedStateHandle.get<String>(CameraViewModel.KEY_LENS_FACING))
        assertEquals("AUTO", savedStateHandle.get<String>(CameraViewModel.KEY_FLASH_MODE))
        assertEquals("TELEPHOTO", savedStateHandle.get<String>(CameraViewModel.KEY_ZOOM_PRESET))
    }

    @Test
    fun updateFoldPosture_halfOpenedTabletop_updatesUiState() = runTest {
        val viewModel = createViewModel()
        advanceUntilIdle()

        viewModel.handleIntent(
            CameraIntent.UpdateFoldPosture(CameraFoldPosture.HALF_OPENED_TABLETOP)
        )

        assertEquals(CameraFoldPosture.HALF_OPENED_TABLETOP, viewModel.uiState.value.foldPosture)
    }

    @Test
    fun capturePhoto_whenSucceeds_updatesSavedMetadataAndShowsFriendlyToast() = runTest {
        val fakeController = FakeTigrisCameraController()
        val viewModel = createViewModel(cameraController = fakeController)
        advanceUntilIdle()

        val stubUri = createStubUri()
        fakeController.nextCaptureResult = Result.success(
            SavedPhotoResult(
                uri = stubUri,
                displayName = "TIGRIS_20261202_095500_001.jpg",
                width = 4000,
                height = 3000
            )
        )

        viewModel.handleIntent(CameraIntent.CapturePhoto)
        runCurrent()

        assertEquals(
            "TIGRIS_20261202_095500_001.jpg",
            viewModel.uiState.value.lastSavedPhotoName
        )
        assertEquals(
            "content://media/external/images/media/1",
            viewModel.uiState.value.lastSavedPhotoUri
        )
        val toast = viewModel.uiState.value.toast
        assertNotNull(toast)
        assertEquals(CameraViewModel.TOAST_PHOTO_SAVED, toast?.message)
        assertEquals(R.drawable.ic_check, toast?.iconRes)
        assertFalse(toast?.isProblem ?: true)

        advanceTimeBy(CameraViewModel.TOAST_AUTO_CLEAR_MS)
        runCurrent()
        assertNull(viewModel.uiState.value.toast)
    }

    @Test
    fun init_withPopulatedSavedStateHandle_restoresAllFieldsIncludingBottomModeAndPose() = runTest {
        val savedStateHandle = SavedStateHandle(
            mapOf(
                CameraViewModel.KEY_BOTTOM_MODE to CameraBottomMode.FILTER.name,
                CameraViewModel.KEY_SELECTED_POSE_ID to "her_standing_hip",
                CameraViewModel.KEY_SELECTED_PACK_ID to "tiger_gold_200",
                CameraViewModel.KEY_LENS_FACING to CameraLensFacing.FRONT.name,
                CameraViewModel.KEY_FLASH_MODE to CameraFlashMode.ON.name,
                CameraViewModel.KEY_EV_VALUE to -0.8f,
                CameraViewModel.KEY_ZOOM_PRESET to CameraZoomPreset.TELEPHOTO.name,
                CameraViewModel.KEY_IS_THEME_STUDIO_OPEN to true
            )
        )
        val fakeFilterRepo = FakeFilterRepository(listOf(originalPack, tigerGoldPack))
        val fakePoseRepo = FakePoseTemplateRepository(listOf(standingPose, sittingPose))
        val fakeController = FakeTigrisCameraController()

        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            filterRepository = fakeFilterRepo,
            poseTemplateRepository = fakePoseRepo,
            cameraController = fakeController
        )
        advanceUntilIdle()

        assertEquals(CameraBottomMode.FILTER, viewModel.uiState.value.bottomMode)
        assertEquals("her_standing_hip", viewModel.uiState.value.selectedPoseId)
        assertSame(
            fakePoseRepo.outlineFor("her_standing_hip"),
            viewModel.uiState.value.selectedPoseOutline
        )
        assertEquals("tiger_gold_200", viewModel.uiState.value.selectedPackId)
        assertEquals(CameraLensFacing.FRONT, viewModel.uiState.value.lensFacing)
        assertEquals(CameraFlashMode.ON, viewModel.uiState.value.flashMode)
        assertEquals(-0.8f, viewModel.uiState.value.evValue, 0.001f)
        assertEquals(CameraZoomPreset.TELEPHOTO, viewModel.uiState.value.zoomPreset)
        assertTrue(viewModel.uiState.value.isThemeStudioOpen)

        fakeController.markCameraReady()
        advanceUntilIdle()

        assertEquals(-0.8f, fakeController.lastExposureEv ?: 0f, 0.001f)
        assertEquals(2.0f, fakeController.controlState.value.zoomRatio, 0.001f)

        viewModel.handleIntent(CameraIntent.CloseThemeStudio)
        assertFalse(viewModel.uiState.value.isThemeStudioOpen)
        assertEquals(
            false,
            savedStateHandle.get<Boolean>(CameraViewModel.KEY_IS_THEME_STUDIO_OPEN)
        )
    }

    private fun createViewModel(
        savedStateHandle: SavedStateHandle = SavedStateHandle(),
        filterRepository: FilterRepository = FakeFilterRepository(listOf(originalPack)),
        poseTemplateRepository: PoseTemplateRepository = FakePoseTemplateRepository(
            listOf(standingPose, sittingPose)
        ),
        themeRepository: AtelierThemeRepository = FakeAtelierThemeRepository(),
        cameraController: TigrisCameraController = FakeTigrisCameraController()
    ): CameraViewModel = CameraViewModel(
        savedStateHandle = savedStateHandle,
        filterRepository = filterRepository,
        poseTemplateRepository = poseTemplateRepository,
        themeRepository = themeRepository,
        cameraController = cameraController,
        computeDispatcher = testDispatcher
    )

    private class FakeFilterRepository(initialPacks: List<FilterPack>) : FilterRepository {
        private val _packs = MutableStateFlow(initialPacks)
        override val packs: StateFlow<List<FilterPack>> = _packs.asStateFlow()

        val loadedPackIds = mutableListOf<String>()
        private val stubBitmap: Bitmap = allocateStubInstance(Bitmap::class.java)

        override suspend fun loadHaldLut(packId: String): Bitmap {
            loadedPackIds.add(packId)
            return stubBitmap
        }
    }

    private class FakePoseTemplateRepository(initialTemplates: List<PoseTemplate>) :
        PoseTemplateRepository {
        private val _templates = MutableStateFlow(initialTemplates)
        override val templates: StateFlow<List<PoseTemplate>> = _templates.asStateFlow()

        private val outlines = HashMap<String, ImageBitmap>()

        fun outlineFor(poseId: String): ImageBitmap = outlines.getOrPut(poseId) {
            FakeImageBitmap(width = 8, height = 8)
        }

        override suspend fun loadOutline(poseId: String): ImageBitmap = outlineFor(poseId)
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

    private class FakeAtelierThemeRepository : AtelierThemeRepository {
        private val _themeConfig = MutableStateFlow(AtelierThemeConfig())
        override val themeConfig: Flow<AtelierThemeConfig> = _themeConfig.asStateFlow()

        override suspend fun updateAccent(accent: AtelierAccent) {
            _themeConfig.update { it.copy(accent = accent) }
        }

        override suspend fun updateCustomHue(hue: Float) {
            _themeConfig.update { it.copy(customHue = hue) }
        }

        override suspend fun updateGridOverlayStyle(style: GridOverlayStyle) {
            _themeConfig.update { it.copy(gridOverlayStyle = style) }
        }

        override suspend fun updateSurfaceStyle(style: AtelierSurfaceStyle) {
            _themeConfig.update { it.copy(surfaceStyle = style) }
        }

        override suspend fun updateHapticsEnabled(enabled: Boolean) {
            _themeConfig.update { it.copy(hapticsEnabled = enabled) }
        }

        override suspend fun updateConfig(config: AtelierThemeConfig) {
            _themeConfig.value = config
        }

        override suspend fun resetToDefault() {
            _themeConfig.value = AtelierThemeConfig()
        }
    }

    private class FakeTigrisCameraController : TigrisCameraController {
        private val _controlState = MutableStateFlow(CameraControlState())
        override val controlState: StateFlow<CameraControlState> = _controlState.asStateFlow()

        override val renderer: CameraGlRenderer by lazy { CameraGlRenderer() }

        var lastSetLutPackId: String? = null
        var lastSetLutParams: LutRenderParams? = null
        var lastExposureEv: Float? = null
        var nextCaptureResult: Result<SavedPhotoResult> =
            Result.failure(IllegalStateException("Not configured"))

        fun markCameraReady() {
            _controlState.update { it.copy(isCameraReady = true) }
        }

        fun emitControllerError(message: String?) {
            _controlState.update { it.copy(lastError = message) }
        }

        override fun bindToLifecycle(lifecycleOwner: LifecycleOwner, display: Display?) = Unit

        override fun updateDisplay(display: Display?) = Unit

        override fun unbind() = Unit

        override fun release() = Unit

        override fun switchLens() {
            val next = if (_controlState.value.lensFacing == CameraLensFacing.BACK) {
                CameraLensFacing.FRONT
            } else {
                CameraLensFacing.BACK
            }
            setLensFacing(next)
        }

        override fun setLensFacing(facing: CameraLensFacing) {
            _controlState.update { it.copy(lensFacing = facing) }
        }

        override fun setFlashMode(mode: CameraFlashMode) {
            _controlState.update { it.copy(flashMode = mode) }
        }

        override fun selectZoomPreset(preset: CameraZoomPreset) {
            setZoomRatio(preset.ratio)
        }

        override fun setZoomRatio(ratio: Float) {
            _controlState.update { it.copy(zoomRatio = ratio) }
        }

        override fun setExposureCompensationIndex(index: Int) {
            _controlState.update { it.copy(exposureIndex = index) }
        }

        override fun setExposureCompensationEv(ev: Float) {
            lastExposureEv = ev
        }

        override fun tapToFocus(
            x: Float,
            y: Float,
            viewWidth: Int,
            viewHeight: Int,
            display: Display?
        ) = Unit

        override fun setLut(packId: String, haldBitmap: Bitmap, params: LutRenderParams) {
            lastSetLutPackId = packId
            lastSetLutParams = params
            _controlState.update { it.copy(activePackId = packId, activeLutParams = params) }
        }

        override fun updateLutParams(params: LutRenderParams) {
            lastSetLutParams = params
            _controlState.update { it.copy(activeLutParams = params) }
        }

        override fun clearLut() {
            lastSetLutPackId = null
            lastSetLutParams = LutRenderParams.IDENTITY
            _controlState.update {
                it.copy(activePackId = null, activeLutParams = LutRenderParams.IDENTITY)
            }
        }

        override suspend fun capturePhoto(): Result<SavedPhotoResult> = nextCaptureResult
    }

    private companion object {
        private val stubUriClass: Class<*> by lazy {
            val bytes = buildStubUriClassBytes()
            object : ClassLoader(CameraViewModelTest::class.java.classLoader) {
                fun loadStub(): Class<*> = defineClass(
                    "com.loctandev.tigriscam.feature.camera.StubUri",
                    bytes,
                    0,
                    bytes.size
                )
            }.loadStub()
        }

        fun createStubUri(): Uri = allocateStubInstance(stubUriClass) as Uri

        /**
         * Builds a minimal JVM classfile extending `android.net.Uri` with `toString()`
         * so JVM unit tests can instantiate [Uri] without Robolectric or Mockito.
         */
        private fun buildStubUriClassBytes(): ByteArray {
            val constantPool = mutableListOf<Pair<Int, Any>>()
            fun addUtf8(value: String): Int {
                constantPool += 1 to value.toByteArray(Charsets.UTF_8)
                return constantPool.size
            }
            fun addClass(internalName: String): Int {
                val nameIndex = addUtf8(internalName)
                constantPool += 7 to nameIndex
                return constantPool.size
            }
            fun addString(value: String): Int {
                val utf8Index = addUtf8(value)
                constantPool += 8 to utf8Index
                return constantPool.size
            }

            val thisClass = addClass("com/loctandev/tigriscam/feature/camera/StubUri")
            val superClass = addClass("android/net/Uri")
            val toStringName = addUtf8("toString")
            val toStringDesc = addUtf8("()Ljava/lang/String;")
            val codeAttrName = addUtf8("Code")
            val uriStringConst = addString("content://media/external/images/media/1")
            val bytecode = byteArrayOf(0x12, uriStringConst.toByte(), 0xB0.toByte())

            val buffer = ByteArrayOutputStream()
            DataOutputStream(buffer).use { out ->
                out.writeInt(0xCAFEBABE.toInt())
                out.writeShort(0)
                out.writeShort(52)
                out.writeShort(constantPool.size + 1)
                for ((tag, value) in constantPool) {
                    out.writeByte(tag)
                    if (tag == 1) {
                        val bytes = value as ByteArray
                        out.writeShort(bytes.size)
                        out.write(bytes)
                    } else {
                        out.writeShort(value as Int)
                    }
                }
                out.writeShort(0x0021)
                out.writeShort(thisClass)
                out.writeShort(superClass)
                out.writeShort(0)
                out.writeShort(0)
                out.writeShort(1)
                out.writeShort(0x0001)
                out.writeShort(toStringName)
                out.writeShort(toStringDesc)
                out.writeShort(1)
                out.writeShort(codeAttrName)
                out.writeInt(12 + bytecode.size)
                out.writeShort(1)
                out.writeShort(1)
                out.writeInt(bytecode.size)
                out.write(bytecode)
                out.writeShort(0)
                out.writeShort(0)
                out.writeShort(0)
            }
            return buffer.toByteArray()
        }

        @Suppress("UNCHECKED_CAST")
        fun <T> allocateStubInstance(clazz: Class<T>): T {
            val unsafeField = Unsafe::class.java.getDeclaredField("theUnsafe")
            unsafeField.isAccessible = true
            val unsafe = unsafeField.get(null) as Unsafe
            return unsafe.allocateInstance(clazz) as T
        }
    }
}
