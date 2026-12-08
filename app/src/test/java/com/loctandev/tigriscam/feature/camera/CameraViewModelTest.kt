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
import com.loctandev.tigriscam.ai.AffordanceKind
import com.loctandev.tigriscam.ai.AutoShutterMode
import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.AutoShutterStep
import com.loctandev.tigriscam.ai.AutoShutterTriggerReason
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.DirectorShotScale
import com.loctandev.tigriscam.ai.MediaPipePerception
import com.loctandev.tigriscam.ai.NormalizedAnchor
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

    private val lookBackPose = PoseTemplate(
        id = "her_look_back",
        category = PoseCategory.HER,
        displayName = "Quay đầu nhìn",
        assetPath = "poses/her_look_back.png"
    )

    private val cafeChinRestPose = PoseTemplate(
        id = "her_cafe_chin_rest",
        category = PoseCategory.HER,
        displayName = "Chống cằm bàn cafe",
        assetPath = "poses/her_cafe_chin_rest.png"
    )

    private val duoHoldingPose = PoseTemplate(
        id = "duo_holding_hands",
        category = PoseCategory.DUO,
        displayName = "Nắm tay dạo phố",
        assetPath = "poses/duo_holding_hands.png"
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
    fun selectBottomMode_filter_triggersRefreshRemoteFiltersAndHotAddsPacks() = runTest {
        val fakeFilterRepo = FakeFilterRepository(listOf(originalPack))
        fakeFilterRepo.onRefreshRemoteFilters = {
            fakeFilterRepo.emitPacks(listOf(originalPack, tigerGoldPack))
        }
        val viewModel = createViewModel(filterRepository = fakeFilterRepo)
        advanceUntilIdle()

        assertEquals(0, fakeFilterRepo.refreshRemoteFiltersCallCount)

        viewModel.handleIntent(CameraIntent.SelectBottomMode(CameraBottomMode.POSE))
        advanceUntilIdle()
        assertEquals(0, fakeFilterRepo.refreshRemoteFiltersCallCount)

        viewModel.handleIntent(CameraIntent.SelectBottomMode(CameraBottomMode.FILTER))
        advanceUntilIdle()

        assertEquals(1, fakeFilterRepo.refreshRemoteFiltersCallCount)
        assertEquals(listOf(originalPack, tigerGoldPack), viewModel.uiState.value.packs)
        assertNull(viewModel.uiState.value.toast)
    }

    @Test
    fun selectBottomMode_filterWhenRefreshFails_ignoresFailureWithoutToast() = runTest {
        val fakeFilterRepo = FakeFilterRepository(listOf(originalPack))
        fakeFilterRepo.nextRefreshResult =
            Result.failure(IllegalStateException("Vault unreachable"))
        val viewModel = createViewModel(filterRepository = fakeFilterRepo)
        advanceUntilIdle()

        viewModel.handleIntent(CameraIntent.SelectBottomMode(CameraBottomMode.FILTER))
        advanceUntilIdle()

        assertEquals(1, fakeFilterRepo.refreshRemoteFiltersCallCount)
        assertNull(viewModel.uiState.value.toast)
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

    @Test
    fun directorOutput_top3Poses_reordersWithoutOverridingManualPoseSelection() = runTest {
        val allPoses = listOf(
            standingPose,
            sittingPose,
            lookBackPose,
            cafeChinRestPose,
            duoHoldingPose
        )
        val fakePoseRepo = FakePoseTemplateRepository(allPoses)
        val fakeDirector = FakeDirectorCoordinator()
        val viewModel = createViewModel(
            poseTemplateRepository = fakePoseRepo,
            directorCoordinator = fakeDirector
        )
        advanceUntilIdle()

        viewModel.handleIntent(CameraIntent.SelectPose(standingPose.id))
        advanceUntilIdle()
        assertEquals(standingPose.id, viewModel.uiState.value.selectedPoseId)
        assertEquals(standingPose.id, fakeDirector.lastSelectedPoseId)

        fakeDirector.emitOutput(
            sampleDirectorOutput(
                topPoseIds = listOf(duoHoldingPose.id, cafeChinRestPose.id, lookBackPose.id),
                recommendedFilterId = "tiger_gold_200",
                deltaPitchDeg = -6.2f
            )
        )
        runCurrent()

        assertEquals(
            listOf(
                duoHoldingPose.id,
                cafeChinRestPose.id,
                lookBackPose.id,
                standingPose.id,
                sittingPose.id
            ),
            viewModel.uiState.value.orderedPoseTemplates.map { it.id }
        )
        assertEquals(
            setOf(duoHoldingPose.id, cafeChinRestPose.id, lookBackPose.id),
            viewModel.uiState.value.aiRecommendedPoseIds
        )
        assertEquals("tiger_gold_200", viewModel.uiState.value.aiRecommendedFilterId)
        assertEquals(-6.2f, viewModel.uiState.value.aiDeltaPitchDeg, 0.001f)
        assertEquals(standingPose.id, viewModel.uiState.value.selectedPoseId)
    }

    @Test
    fun directorOutput_poseAnchorAndMatchScore_updatesOverlayStateOnlyWhenPoseSelected() = runTest {
        val fakeDirector = FakeDirectorCoordinator()
        val viewModel = createViewModel(directorCoordinator = fakeDirector)
        advanceUntilIdle()

        val predictedAnchor = NormalizedAnchor(cx = 0.62f, cy = 0.48f, h = 0.74f)
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                anchor = predictedAnchor,
                poseMatchScore = 0.92f
            )
        )
        runCurrent()

        // No pose selected -> fallback to default center anchor and unmatched
        assertEquals(NormalizedAnchor(), viewModel.uiState.value.poseAnchor)
        assertFalse(viewModel.uiState.value.isPoseMatched)

        // Selecting a pose applies AI anchor & score >= 0.88f
        viewModel.handleIntent(CameraIntent.SelectPose(standingPose.id))
        runCurrent()
        assertEquals(predictedAnchor, viewModel.uiState.value.poseAnchor)
        assertTrue(viewModel.uiState.value.isPoseMatched)

        // Below threshold -> unmatched while retaining live anchor
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                anchor = NormalizedAnchor(cx = 0.55f, cy = 0.51f, h = 0.68f),
                poseMatchScore = 0.879f
            )
        )
        runCurrent()
        assertEquals(
            NormalizedAnchor(cx = 0.55f, cy = 0.51f, h = 0.68f),
            viewModel.uiState.value.poseAnchor
        )
        assertFalse(viewModel.uiState.value.isPoseMatched)

        // Exact threshold 0.88f -> matched
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                anchor = predictedAnchor,
                poseMatchScore = 0.88f
            )
        )
        runCurrent()
        assertTrue(viewModel.uiState.value.isPoseMatched)

        // Clearing pose resets anchor & match state
        viewModel.handleIntent(CameraIntent.SelectPose(null))
        runCurrent()
        assertEquals(NormalizedAnchor(), viewModel.uiState.value.poseAnchor)
        assertFalse(viewModel.uiState.value.isPoseMatched)
    }

    @Test
    fun toggleAutoShutter_whenToggled_persistsSavedStateAndUpdatesCoordinator() = runTest {
        val savedStateHandle = SavedStateHandle()
        val fakeDirector = FakeDirectorCoordinator()
        val viewModel = createViewModel(
            savedStateHandle = savedStateHandle,
            directorCoordinator = fakeDirector
        )
        advanceUntilIdle()

        assertEquals(AutoShutterMode.OFF, viewModel.uiState.value.autoShutterMode)
        assertEquals(AutoShutterMode.OFF, fakeDirector.lastAutoShutterMode)

        viewModel.handleIntent(CameraIntent.ToggleAutoShutter)
        assertEquals(AutoShutterMode.POSE_OR_PALM, viewModel.uiState.value.autoShutterMode)
        assertEquals(AutoShutterMode.POSE_OR_PALM, fakeDirector.lastAutoShutterMode)
        assertEquals(
            AutoShutterMode.POSE_OR_PALM.name,
            savedStateHandle.get<String>(CameraViewModel.KEY_AUTO_SHUTTER_MODE)
        )

        viewModel.handleIntent(CameraIntent.ToggleAutoShutter)
        assertEquals(AutoShutterMode.OFF, viewModel.uiState.value.autoShutterMode)
        assertEquals(AutoShutterMode.OFF, fakeDirector.lastAutoShutterMode)
        assertEquals(
            AutoShutterMode.OFF.name,
            savedStateHandle.get<String>(CameraViewModel.KEY_AUTO_SHUTTER_MODE)
        )

        val restoredViewModel = createViewModel(
            savedStateHandle = SavedStateHandle(
                mapOf(CameraViewModel.KEY_AUTO_SHUTTER_MODE to AutoShutterMode.POSE_OR_PALM.name)
            ),
            directorCoordinator = fakeDirector
        )
        advanceUntilIdle()
        assertEquals(AutoShutterMode.POSE_OR_PALM, restoredViewModel.uiState.value.autoShutterMode)
        assertEquals(AutoShutterMode.POSE_OR_PALM, fakeDirector.lastAutoShutterMode)
    }

    @Test
    fun autoShutter_whenFireTransitionsFalseToTrue_capturesOnceAndRespectsCooldown() = runTest {
        val fakeController = FakeTigrisCameraController()
        val fakeDirector = FakeDirectorCoordinator()
        val stubUri = createStubUri()
        fakeController.nextCaptureResult = Result.success(
            SavedPhotoResult(
                uri = stubUri,
                displayName = "TIGRIS_AUTO_001.jpg",
                width = 4000,
                height = 3000
            )
        )

        val viewModel = createViewModel(
            cameraController = fakeController,
            directorCoordinator = fakeDirector
        )
        advanceUntilIdle()
        viewModel.handleIntent(CameraIntent.ToggleAutoShutter)

        fakeDirector.emitOutput(
            sampleDirectorOutput(
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.COUNTDOWN_1,
                    countdownNumber = 1,
                    triggerReason = AutoShutterTriggerReason.POSE_MATCH
                )
            )
        )
        runCurrent()
        assertEquals(0, fakeController.captureCount)
        assertEquals(1, viewModel.uiState.value.autoShutterStatus.countdownNumber)

        // First FIRE transition -> captures once
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.FIRE,
                    triggerReason = AutoShutterTriggerReason.POSE_MATCH
                )
            )
        )
        runCurrent()
        assertEquals(1, fakeController.captureCount)

        // Repeated FIRE without false->true transition does not capture again
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 1_100L,
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.FIRE,
                    triggerReason = AutoShutterTriggerReason.POSE_MATCH
                )
            )
        )
        runCurrent()
        assertEquals(1, fakeController.captureCount)

        // Cooldown resets edge trigger
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 1_200L,
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.COOLDOWN,
                    remainingCooldownMs = 2000L
                )
            )
        )
        runCurrent()
        assertEquals(1, fakeController.captureCount)

        // While already capturing, FIRE does not trigger overlapping capture
        fakeController.setCapturing(true)
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 4_000L,
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.FIRE,
                    triggerReason = AutoShutterTriggerReason.OPEN_PALM
                )
            )
        )
        runCurrent()
        assertEquals(1, fakeController.captureCount)

        // After cooldown and capture idle, next FIRE triggers capture once more
        fakeController.setCapturing(false)
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 4_100L,
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.COOLDOWN,
                    remainingCooldownMs = 2000L
                )
            )
        )
        runCurrent()
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 7_000L,
                autoShutterStatus = AutoShutterStatus(
                    mode = AutoShutterMode.POSE_OR_PALM,
                    step = AutoShutterStep.FIRE,
                    triggerReason = AutoShutterTriggerReason.OPEN_PALM
                )
            )
        )
        runCurrent()
        assertEquals(2, fakeController.captureCount)
    }

    @Test
    fun aiDebugSheet_openAndCloseIntents_toggleIsAiDebugOpen() = runTest {
        val viewModel = createViewModel()
        advanceUntilIdle()

        assertFalse(viewModel.uiState.value.isAiDebugOpen)

        viewModel.handleIntent(CameraIntent.OpenAiDebug)
        assertTrue(viewModel.uiState.value.isAiDebugOpen)

        viewModel.handleIntent(CameraIntent.CloseAiDebug)
        assertFalse(viewModel.uiState.value.isAiDebugOpen)
    }

    @Test
    fun analyzeCameraFrame_withTelemetry_forwardsBitmapAndSensorStateToCoordinator() = runTest {
        val fakeDirector = FakeDirectorCoordinator()
        val viewModel = createViewModel(directorCoordinator = fakeDirector)
        advanceUntilIdle()

        viewModel.handleIntent(
            CameraIntent.UpdateSensorAngles(pitchDegrees = 8.5f, rollDegrees = -1.2f)
        )
        viewModel.handleIntent(CameraIntent.SelectZoomPreset(CameraZoomPreset.TELEPHOTO))
        runCurrent()

        val stubBitmap = allocateStubInstance(Bitmap::class.java)
        viewModel.handleIntent(
            CameraIntent.AnalyzeCameraFrame(bitmap224 = stubBitmap, timestampMs = 12345L)
        )

        assertSame(stubBitmap, fakeDirector.lastAnalyzedBitmap)
        assertEquals(8.5f, fakeDirector.lastPitchDeg ?: 0f, 0.001f)
        assertEquals(-1.2f, fakeDirector.lastRollDeg ?: 0f, 0.001f)
        assertEquals(2.0f, fakeDirector.lastZoomRatio ?: 0f, 0.001f)
        assertEquals(12345L, fakeDirector.lastTimestampMs)
    }

    @Test
    fun onCleared_whenViewModelCleared_closesDirectorCoordinator() = runTest {
        val fakeDirector = FakeDirectorCoordinator()
        val viewModel = createViewModel(directorCoordinator = fakeDirector)
        advanceUntilIdle()

        assertFalse(fakeDirector.isClosed)
        val onClearedMethod = CameraViewModel::class.java.getDeclaredMethod("onCleared")
        onClearedMethod.isAccessible = true
        onClearedMethod.invoke(viewModel)

        assertTrue(fakeDirector.isClosed)
    }

    @Test
    fun aiAutoDirector_whenEnabled_autoFillsPoseZoomFilterAndRespectsManualOverride() = runTest {
        val fakeFilterRepo = FakeFilterRepository(listOf(originalPack, tigerGoldPack))
        val fakePoseRepo = FakePoseTemplateRepository(
            listOf(standingPose, sittingPose, cafeChinRestPose, lookBackPose)
        )
        val fakeController = FakeTigrisCameraController()
        val fakeDirector = FakeDirectorCoordinator()
        val viewModel = createViewModel(
            filterRepository = fakeFilterRepo,
            poseTemplateRepository = fakePoseRepo,
            cameraController = fakeController,
            directorCoordinator = fakeDirector,
            defaultAiAutoDirectorEnabled = true
        )
        advanceUntilIdle()
        assertTrue(viewModel.uiState.value.isAiAutoDirectorEnabled)

        viewModel.handleIntent(
            CameraIntent.UpdateSensorAngles(pitchDegrees = -4.5f, rollDegrees = 0.4f)
        )
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 2_000L,
                topPoseIds = listOf(cafeChinRestPose.id, standingPose.id),
                recommendedFilterId = tigerGoldPack.id,
                anchor = NormalizedAnchor(cx = 0.48f, cy = 0.50f, h = 0.56f)
            ).copy(affordanceKind = AffordanceKind.TABLE_INTERACT)
        )
        advanceUntilIdle()

        // AI automatically fills cafe pose, 1.35x focal length, and film preset!
        assertEquals(cafeChinRestPose.id, viewModel.uiState.value.selectedPoseId)
        assertEquals(1.35f, fakeController.controlState.value.zoomRatio, 0.06f)
        assertEquals(tigerGoldPack.id, viewModel.uiState.value.selectedPackId)
        assertTrue(viewModel.uiState.value.isCameraAngleMatched)

        // Manual pose selection locks out auto-pose override
        viewModel.handleIntent(CameraIntent.SelectPose(lookBackPose.id))
        advanceUntilIdle()
        fakeDirector.emitOutput(
            sampleDirectorOutput(
                timestampMs = 4_000L,
                topPoseIds = listOf(standingPose.id)
            )
        )
        advanceUntilIdle()
        assertEquals(lookBackPose.id, viewModel.uiState.value.selectedPoseId)

        // Tapping 1-tap AI director unlocks manual lock and re-configures to live scene
        viewModel.handleIntent(CameraIntent.RequestAiSceneDirector)
        advanceUntilIdle()
        assertEquals(standingPose.id, viewModel.uiState.value.selectedPoseId)
    }

    private fun sampleDirectorOutput(
        timestampMs: Long = 1_000L,
        topPoseIds: List<String> = listOf(standingPose.id, sittingPose.id),
        recommendedFilterId: String = "original",
        deltaPitchDeg: Float = 0f,
        anchor: NormalizedAnchor = NormalizedAnchor(),
        poseMatchScore: Float = 0f,
        autoShutterStatus: AutoShutterStatus = AutoShutterStatus()
    ): DirectorFrameOutput = DirectorFrameOutput(
        timestampMs = timestampMs,
        topSceneId = "cafe_table",
        topSceneScore = 0.82f,
        sceneScores = List(12) { 0.08f },
        shotScale = DirectorShotScale.HALF_BODY,
        shotScaleScore = 0.90f,
        topPoseIds = topPoseIds,
        topPoseScores = List(topPoseIds.size) { 0.7f },
        recommendedFilterId = recommendedFilterId,
        recommendedFilterScore = 0.75f,
        deltaPitchDeg = deltaPitchDeg,
        deltaRollDeg = 0f,
        deltaZoomLog2 = 0f,
        anchor = anchor,
        poseMatchScore = poseMatchScore,
        perception = MediaPipePerception(personCount = 1),
        autoShutterStatus = autoShutterStatus,
        inferenceLatencyMs = 4.2f,
        aiFps = 10.5f,
        isThrottled = false
    )

    private fun createViewModel(
        savedStateHandle: SavedStateHandle = SavedStateHandle(),
        filterRepository: FilterRepository = FakeFilterRepository(listOf(originalPack)),
        poseTemplateRepository: PoseTemplateRepository = FakePoseTemplateRepository(
            listOf(standingPose, sittingPose)
        ),
        themeRepository: AtelierThemeRepository = FakeAtelierThemeRepository(),
        cameraController: TigrisCameraController = FakeTigrisCameraController(),
        directorCoordinator: DirectorCoordinator = FakeDirectorCoordinator(),
        defaultAiAutoDirectorEnabled: Boolean = false
    ): CameraViewModel = CameraViewModel(
        savedStateHandle = savedStateHandle,
        filterRepository = filterRepository,
        poseTemplateRepository = poseTemplateRepository,
        themeRepository = themeRepository,
        cameraController = cameraController,
        directorCoordinator = directorCoordinator,
        computeDispatcher = testDispatcher,
        defaultAiAutoDirectorEnabled = defaultAiAutoDirectorEnabled
    )

    private class FakeFilterRepository(initialPacks: List<FilterPack>) : FilterRepository {
        private val _packs = MutableStateFlow(initialPacks)
        override val packs: StateFlow<List<FilterPack>> = _packs.asStateFlow()

        val loadedPackIds = mutableListOf<String>()
        var refreshRemoteFiltersCallCount: Int = 0
        var nextRefreshResult: Result<List<FilterPack>>? = null
        var onRefreshRemoteFilters: (() -> Unit)? = null
        private val stubBitmap: Bitmap = allocateStubInstance(Bitmap::class.java)

        fun emitPacks(updatedPacks: List<FilterPack>) {
            _packs.value = updatedPacks
        }

        override suspend fun loadHaldLut(packId: String): Bitmap {
            loadedPackIds.add(packId)
            return stubBitmap
        }

        override suspend fun refreshRemoteFilters(): Result<List<FilterPack>> {
            refreshRemoteFiltersCallCount += 1
            onRefreshRemoteFilters?.invoke()
            return nextRefreshResult ?: Result.success(_packs.value)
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

    private class FakeDirectorCoordinator : DirectorCoordinator {
        private val _output = MutableStateFlow<DirectorFrameOutput?>(null)
        override val output: StateFlow<DirectorFrameOutput?> = _output.asStateFlow()

        var lastAutoShutterMode: AutoShutterMode? = null
        var lastSelectedPoseId: String? = null
        var lastAnalyzedBitmap: Bitmap? = null
        var lastPitchDeg: Float? = null
        var lastRollDeg: Float? = null
        var lastZoomRatio: Float? = null
        var lastTimestampMs: Long? = null
        var isClosed: Boolean = false

        fun emitOutput(value: DirectorFrameOutput?) {
            _output.value = value
        }

        override fun setAutoShutterMode(mode: AutoShutterMode) {
            lastAutoShutterMode = mode
        }

        override fun setSelectedPoseId(poseId: String?) {
            lastSelectedPoseId = poseId
        }

        override fun analyzeFrame(
            bitmap224: Bitmap,
            pitchDeg: Float,
            rollDeg: Float,
            zoomRatio: Float,
            timestampMs: Long
        ) {
            lastAnalyzedBitmap = bitmap224
            lastPitchDeg = pitchDeg
            lastRollDeg = rollDeg
            lastZoomRatio = zoomRatio
            lastTimestampMs = timestampMs
        }

        override fun close() {
            isClosed = true
        }
    }

    private class FakeTigrisCameraController : TigrisCameraController {
        private val _controlState = MutableStateFlow(CameraControlState())
        override val controlState: StateFlow<CameraControlState> = _controlState.asStateFlow()

        override val renderer: CameraGlRenderer by lazy { CameraGlRenderer() }

        var lastSetLutPackId: String? = null
        var lastSetLutParams: LutRenderParams? = null
        var lastExposureEv: Float? = null
        var captureCount: Int = 0
        var nextCaptureResult: Result<SavedPhotoResult> =
            Result.failure(IllegalStateException("Not configured"))

        fun markCameraReady() {
            _controlState.update { it.copy(isCameraReady = true) }
        }

        fun setCapturing(capturing: Boolean) {
            _controlState.update { it.copy(isCapturing = capturing) }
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

        override suspend fun capturePhoto(): Result<SavedPhotoResult> {
            captureCount += 1
            return nextCaptureResult
        }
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
