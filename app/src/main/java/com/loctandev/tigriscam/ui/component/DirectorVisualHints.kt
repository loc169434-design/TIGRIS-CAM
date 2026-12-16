package com.loctandev.tigriscam.ui.component

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ai.AestheticHarmonyReport
import com.loctandev.tigriscam.ai.AestheticHarmonyRule
import com.loctandev.tigriscam.ai.AffordanceKind
import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.DeadZoneTriageMode
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ai.LightingCondition
import com.loctandev.tigriscam.ai.PerspectiveGeometry
import com.loctandev.tigriscam.ai.PerspectiveSide
import com.loctandev.tigriscam.ai.SceneLightingReport
import com.loctandev.tigriscam.ai.SubjectCoachAction
import com.loctandev.tigriscam.ai.SubjectPlacementFeedback
import com.loctandev.tigriscam.ai.VerticalPropDetection
import com.loctandev.tigriscam.camera.CameraZoomPreset
import com.loctandev.tigriscam.data.pose.PoseCategory
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

internal const val PITCH_FLAT_DEVICE_LIMIT_DEG = 42f
internal const val MIN_PITCH_GUIDANCE_DEG = 6.0f
internal const val MAX_PITCH_GUIDANCE_DEG = 30.0f
private const val PILL_SURFACE_ALPHA = 0.52f
private val PILL_ICON_SIZE = 14.dp
private val PILL_SHAPE = RoundedCornerShape(50)
private val DEBUG_SHEET_SHAPE = RoundedCornerShape(18.dp)
private val DEBUG_SHEET_COLOR = Color(0xEB0B0C10)
private const val TOP_POSE_DISPLAY_COUNT = 3

/**
 * Guard predicate ensuring [PitchGuidancePill] is only shown during genuine handheld framing
 * (`abs(pitchDegrees) < 42°` and `abs(aiDeltaPitchDeg) in 6°..30°`) and never gets stuck on screen
 * when the phone or emulator rests flat on a desk.
 */
internal fun shouldShowPitchGuidance(
    hasDirectorOutput: Boolean,
    hasToast: Boolean,
    isSensorAvailable: Boolean,
    pitchDegrees: Float,
    aiDeltaPitchDeg: Float
): Boolean = hasDirectorOutput &&
    !hasToast &&
    isSensorAvailable &&
    abs(pitchDegrees) < PITCH_FLAT_DEVICE_LIMIT_DEG &&
    abs(aiDeltaPitchDeg) in MIN_PITCH_GUIDANCE_DEG..MAX_PITCH_GUIDANCE_DEG

/**
 * Whisper-light floating capsule pitch correction pill shown when
 * `abs(deltaPitchDeg) in 6.0f..30.0f`. Displays directional arrow + concise Vietnamese prompt.
 */
@Composable
fun PitchGuidancePill(deltaPitchDeg: Float, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    var lastRaiseDirection by remember { mutableStateOf(true) }
    val isVisible = abs(deltaPitchDeg) in MIN_PITCH_GUIDANCE_DEG..MAX_PITCH_GUIDANCE_DEG
    if (isVisible) {
        lastRaiseDirection = deltaPitchDeg > 0f
    }

    Box(
        modifier = modifier,
        contentAlignment = Alignment.Center
    ) {
        AnimatedVisibility(
            visible = isVisible,
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val iconRes = if (lastRaiseDirection) {
                R.drawable.ic_arrow_up
            } else {
                R.drawable.ic_arrow_down
            }
            val label = if (lastRaiseDirection) "Nâng máy lên" else "Hạ máy xuống"

            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color.Black.copy(alpha = PILL_SURFACE_ALPHA),
                borderColor = Color.White.copy(alpha = 0.14f),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        painter = painterResource(id = iconRes),
                        contentDescription = label,
                        tint = palette.accentPrimary,
                        modifier = Modifier.size(PILL_ICON_SIZE)
                    )
                    Text(
                        text = label,
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.sp,
                            lineHeight = 16.sp,
                            fontWeight = FontWeight.Medium
                        ),
                        color = palette.ivoryInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

/**
 * Prominent viewfinder coaching pill shown when [DeadZoneTriageMode.UNSHOOTABLE_BLOCKED] detects
 * a covered lens, pitch-black scene, pure-white glare, `< 40cm` blank blur, or extreme roll tilt,
 * explaining why the pose silhouette is suppressed and how to recover framing.
 */
@Composable
fun DeadZoneCoachingPill(badgeVi: String?, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Box(modifier = modifier, contentAlignment = Alignment.Center) {
        AnimatedVisibility(
            visible = !badgeVi.isNullOrBlank(),
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val alertAccent = Color(0xFFFFB74D)
            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color(0xE0090A0F),
                borderColor = alertAccent.copy(alpha = 0.80f),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .clip(CircleShape)
                            .background(palette.cinnabarAlert)
                    )
                    Text(
                        text = badgeVi.orEmpty(),
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.5.sp,
                            lineHeight = 17.sp,
                            fontWeight = FontWeight.SemiBold
                        ),
                        color = alertAccent,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

/**
 * Compact viewfinder pill surfacing sun-glare, harsh-backlight, golden-hour, and night-neon
 * lighting diagnosis + automatic EV rescue.
 */
@Composable
fun LightingCoachPill(lighting: SceneLightingReport?, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val badge = lighting?.coachingBadgeVi

    Box(modifier = modifier, contentAlignment = Alignment.Center) {
        AnimatedVisibility(
            visible = !badge.isNullOrBlank(),
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val cond = lighting?.condition ?: LightingCondition.BALANCED
            val accentColor = when (cond) {
                LightingCondition.HARSH_SUN_GLARE,
                LightingCondition.OVEREXPOSED_WASHOUT -> Color(0xFFFFB74D)

                LightingCondition.HARSH_BACKLIGHT -> Color(0xFFFF8A65)

                LightingCondition.GOLDEN_HOUR_GLOW -> palette.accentPrimary

                LightingCondition.LOW_LIGHT_NEON -> Color(0xFF80DEEA)

                LightingCondition.BALANCED -> Color(0xFFB2DFDB)
            }
            val prefix = when (cond) {
                LightingCondition.HARSH_SUN_GLARE -> "☀ "
                LightingCondition.HARSH_BACKLIGHT -> "◐ "
                LightingCondition.OVEREXPOSED_WASHOUT -> "▲ "
                LightingCondition.GOLDEN_HOUR_GLOW -> "✦ "
                LightingCondition.LOW_LIGHT_NEON -> "☾ "
                LightingCondition.BALANCED -> "✦ "
            }
            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color(0xBA090A0E),
                borderColor = accentColor.copy(alpha = 0.55f),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 5.dp)
            ) {
                Text(
                    text = prefix + badge.orEmpty(),
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 11.5.sp,
                        lineHeight = 15.sp,
                        fontWeight = FontWeight.SemiBold
                    ),
                    color = accentColor,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

/**
 * Live Pinterest "Thuận Mắt" (`Pleasing Composition`) viewfinder pill surfacing Rule-of-Thirds
 * scenic breathing room (`1/3` subject · `2/3` mountain/cafe view), head-clutter branch rescue,
 * and botanical framing score above the zoom dial when scanning empty scenes.
 */
@Composable
fun AestheticHarmonyPill(harmony: AestheticHarmonyReport?, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val badge = harmony?.coachingBadgeVi

    Box(modifier = modifier, contentAlignment = Alignment.Center) {
        AnimatedVisibility(
            visible = !badge.isNullOrBlank(),
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val rule = harmony?.activeRule ?: AestheticHarmonyRule.BALANCED_COMPOSITION
            val accentColor = when (rule) {
                AestheticHarmonyRule.HEAD_CLUTTER_WARNING -> Color(0xFFFF8A65)

                AestheticHarmonyRule.HEAD_CLUTTER_RESCUED -> Color(0xFF64FFDA)

                AestheticHarmonyRule.SCENIC_THIRDS_VIEW -> palette.accentPrimary

                AestheticHarmonyRule.FLORAL_CLEAN_POCKET -> Color(0xFFF48FB1)

                AestheticHarmonyRule.WINDOW_CAFE_BALANCE,
                AestheticHarmonyRule.BALANCED_COMPOSITION -> palette.accentPrimary
            }
            val prefix = when (rule) {
                AestheticHarmonyRule.HEAD_CLUTTER_WARNING -> "⚠ "

                AestheticHarmonyRule.HEAD_CLUTTER_RESCUED -> "✦ "

                AestheticHarmonyRule.SCENIC_THIRDS_VIEW -> "◈ "

                AestheticHarmonyRule.FLORAL_CLEAN_POCKET -> "❀ "

                AestheticHarmonyRule.WINDOW_CAFE_BALANCE,
                AestheticHarmonyRule.BALANCED_COMPOSITION -> "✦ "
            }
            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color(0xCC08090D),
                borderColor = accentColor.copy(alpha = 0.62f),
                contentPadding = PaddingValues(horizontal = 13.dp, vertical = 5.5.dp)
            ) {
                Text(
                    text = prefix + badge.orEmpty(),
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 11.5.sp,
                        lineHeight = 15.sp,
                        fontWeight = FontWeight.SemiBold
                    ),
                    color = accentColor,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

/**
 * Live person-in-frame alignment & pose match pill (`camera vs người`) shown above the zoom dial.
 */
@Composable
fun SubjectPlacementCoachPill(feedback: SubjectPlacementFeedback, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Box(modifier = modifier, contentAlignment = Alignment.Center) {
        AnimatedVisibility(
            visible = feedback.hasPerson && !feedback.guideVi.isNullOrBlank(),
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val isMatched = feedback.action == SubjectCoachAction.POSE_MATCHED
            val dotColor = when (feedback.action) {
                SubjectCoachAction.POSE_MATCHED -> palette.accentPrimary

                SubjectCoachAction.MOVE_LEFT,
                SubjectCoachAction.MOVE_RIGHT -> Color(0xFF64FFDA)

                SubjectCoachAction.TURN_TO_LIGHT -> Color(0xFFFFB74D)

                else -> palette.ivoryInk
            }
            val borderColor = if (isMatched) {
                palette.accentPrimary.copy(alpha = 0.85f)
            } else {
                dotColor.copy(alpha = 0.45f)
            }
            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color(0xCC08090D),
                borderColor = borderColor,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(7.dp)
                            .clip(CircleShape)
                            .background(dotColor)
                    )
                    Text(
                        text = feedback.guideVi.orEmpty(),
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.sp,
                            lineHeight = 16.sp,
                            fontWeight = if (isMatched) FontWeight.Bold else FontWeight.Medium
                        ),
                        color = if (isMatched) palette.accentPrimary else palette.ivoryInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

/**
 * Actionable scene affordance suggestion surfaced on the viewfinder when scanning unfamiliar
 * corners, street poles / tree trunks, steps/ledges, or cluttered backgrounds.
 */
data class SceneSpotterHint(
    val label: String,
    val recommendedPoseId: String? = null,
    val recommendedZoomPreset: CameraZoomPreset? = null
)

/**
 * Computes an actionable [SceneSpotterHint] when no pose silhouette is currently locked (or when
 * a cluttered corner calls for switching to `2x` telephoto framing).
 */
internal fun resolveSceneSpotterHint(
    output: DirectorFrameOutput?,
    selectedPoseId: String?,
    preferredCategory: PoseCategory?,
    currentZoomRatio: Float
): SceneSpotterHint? {
    if (output == null || output.shouldSuppressPoseOverlay) return null
    val isMale = preferredCategory == PoseCategory.HIM
    val isDuo = preferredCategory == PoseCategory.DUO
    val isCrew = preferredCategory == PoseCategory.CREW

    if (selectedPoseId == null && output.affordanceKind == AffordanceKind.BOOK_WORKSPACE) {
        val pose = if (isMale) "him_bookstore_browse" else "her_reading_book_cafe"
        return SceneSpotterHint(
            label = "Thấy sách / bàn học · Chạm bật dáng đọc sách",
            recommendedPoseId = pose
        )
    }

    if (selectedPoseId == null && output.affordanceKind == AffordanceKind.VEHICLE_SIDE) {
        val pose = when {
            isDuo -> "duo_back_to_back_cool"
            isMale -> "him_motorbike_sit_cool"
            else -> "her_motorbike_hip_lean"
        }
        return SceneSpotterHint(
            label = "Có xe đậu đẹp · Chạm bật dáng bên xe",
            recommendedPoseId = pose
        )
    }

    if (selectedPoseId == null && output.affordanceKind == AffordanceKind.FLORAL_GARDEN) {
        val pose = if (isMale) "him_street_crouch_cool" else "her_flower_crouch_touch"
        return SceneSpotterHint(
            label = "Có khóm hoa / cây cảnh · Chạm bật dáng bên hoa",
            recommendedPoseId = pose
        )
    }

    if (selectedPoseId == null && output.affordanceKind == AffordanceKind.TABLE_INTERACT) {
        val pose = when {
            isCrew -> "crew_table_toast"
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_cafe_lean_forward"
            else -> "her_cafe_chin_rest"
        }
        return SceneSpotterHint(
            label = "Thấy bàn cafe · Chạm bật dáng ngồi bàn",
            recommendedPoseId = pose
        )
    }

    if (selectedPoseId == null && output.affordanceKind == AffordanceKind.SIT_PROP) {
        val pose = when {
            isDuo -> "duo_halfbody_embrace"
            isMale -> "him_sitting_steps"
            else -> "her_sitting_ledge"
        }
        return SceneSpotterHint(
            label = "Thấy ghế / bệ ngồi · Chạm bật dáng ngồi",
            recommendedPoseId = pose
        )
    }

    val hasTreeOrPole =
        output.affordanceKind == AffordanceKind.VERTICAL_LEAN ||
            output.topSceneId == "tree_pole_pillar" ||
            (
                output.verticalPropCx != null &&
                    output.verticalPropScore >= VerticalPropDetection.DETECTION_THRESHOLD
                )

    if (selectedPoseId == null && hasTreeOrPole && currentZoomRatio <= 1.40f) {
        val targetPose = when {
            isDuo -> "duo_lean_shoulder"
            isCrew -> "crew_three_standing"
            isMale -> "him_tree_pole_lean"
            else -> "her_tree_pole_lean"
        }
        return SceneSpotterHint(
            label = "Có gốc cây / cột · Chạm bật dáng tựa",
            recommendedPoseId = targetPose
        )
    }

    if (selectedPoseId == null &&
        output.topSceneId in setOf("stairs_steps", "ledge_bench") &&
        output.topSceneScore >= 0.38f &&
        currentZoomRatio <= 1.35f
    ) {
        val targetPose = if (isMale) "him_sitting_steps" else "her_sitting_ledge"
        return SceneSpotterHint(
            label = "Có bậc / ghế · Chạm bật dáng ngồi",
            recommendedPoseId = targetPose
        )
    }

    val needsClutterRescue =
        output.affordanceKind == AffordanceKind.CLUTTER_RESCUE ||
            (output.topSceneScore < 0.30f && output.clutterScore >= 0.16f)

    if (selectedPoseId == null && needsClutterRescue && currentZoomRatio < 1.55f) {
        val closeupPose = when {
            isDuo -> "duo_portrait_cheek"
            isMale -> "him_portrait_three_quarter"
            else -> "her_portrait_side_glow"
        }
        val label = if (output.obstacleCoverage >= 0.40f) {
            "Vướng xe / vật cản · Chạm 2x xóa rối"
        } else {
            "Góc nền rối · Chạm chuyển 2x cận"
        }
        return SceneSpotterHint(
            label = label,
            recommendedPoseId = closeupPose,
            recommendedZoomPreset = CameraZoomPreset.TELEPHOTO
        )
    }

    return null
}

/**
 * Whisper-light clickable viewfinder capsule suggesting a pose/zoom affordance for the live scene.
 */
@Composable
fun SceneSpotterPill(hint: SceneSpotterHint?, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    Box(modifier = modifier, contentAlignment = Alignment.Center) {
        AnimatedVisibility(
            visible = hint != null,
            enter = fadeIn(),
            exit = fadeOut()
        ) {
            val activeLabel = hint?.label.orEmpty()
            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color.Black.copy(alpha = 0.62f),
                borderColor = palette.accentPrimary.copy(alpha = 0.45f),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                modifier = Modifier.clickable(onClick = onClick)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        painter = painterResource(id = R.drawable.ic_pose),
                        contentDescription = activeLabel,
                        tint = palette.accentPrimary,
                        modifier = Modifier.size(PILL_ICON_SIZE)
                    )
                    Text(
                        text = activeLabel,
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.sp,
                            lineHeight = 16.sp,
                            fontWeight = FontWeight.Medium
                        ),
                        color = palette.ivoryInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

/**
 * Gimbal-inspired camera-angle sight + status capsule guiding the user's camera pitch/roll into
 * the ideal angle relative to the live scene.
 */
@Composable
fun SceneCameraAngleSight(
    badgeLabel: String?,
    deltaPitchDeg: Float,
    rollDegrees: Float,
    pitchDegrees: Float,
    isSensorAvailable: Boolean,
    isAngleMatched: Boolean,
    applyTopInsetPadding: Boolean,
    modifier: Modifier = Modifier,
    perspectiveGeometry: PerspectiveGeometry? = null
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val isHandheld = isSensorAvailable && abs(pitchDegrees) < 48f
    val showTargetRing = isHandheld && !isAngleMatched &&
        (abs(deltaPitchDeg) > 3.2f || abs(rollDegrees) > 2.4f)
    val showVanishingLines = perspectiveGeometry?.hasStrongPerspective == true

    Box(modifier = modifier.fillMaxSize()) {
        if (showVanishingLines || showTargetRing) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                if (perspectiveGeometry?.hasStrongPerspective == true) {
                    val vx = (perspectiveGeometry.vanishingPointX ?: 0.5f) * size.width
                    val vy = (perspectiveGeometry.vanishingPointY ?: 0.42f) * size.height
                    val vp = Offset(vx, vy)
                    val rayAlpha = (0.14f + perspectiveGeometry.convergenceScore * 0.16f)
                        .coerceIn(0.14f, 0.30f)
                    val rayColor = palette.accentPrimary.copy(alpha = rayAlpha)
                    val rayStroke = 1.dp.toPx()

                    val drawLeft = perspectiveGeometry.dominantSide != PerspectiveSide.RIGHT_WALL
                    val drawRight = perspectiveGeometry.dominantSide != PerspectiveSide.LEFT_WALL

                    if (drawLeft) {
                        drawLine(
                            color = rayColor,
                            start = Offset(size.width * 0.04f, size.height * 0.88f),
                            end = vp,
                            strokeWidth = rayStroke
                        )
                        drawLine(
                            color = rayColor.copy(alpha = rayAlpha * 0.65f),
                            start = Offset(0f, size.height * 0.18f),
                            end = vp,
                            strokeWidth = rayStroke
                        )
                    }
                    if (drawRight) {
                        drawLine(
                            color = rayColor,
                            start = Offset(size.width * 0.96f, size.height * 0.88f),
                            end = vp,
                            strokeWidth = rayStroke
                        )
                        drawLine(
                            color = rayColor.copy(alpha = rayAlpha * 0.65f),
                            start = Offset(size.width, size.height * 0.18f),
                            end = vp,
                            strokeWidth = rayStroke
                        )
                    }
                    drawCircle(
                        color = palette.accentPrimary.copy(alpha = 0.55f),
                        radius = 3.5.dp.toPx(),
                        center = vp
                    )
                }

                if (showTargetRing) {
                    val center = Offset(size.width * 0.5f, size.height * 0.5f)
                    val pxPerDeg = 2.6.dp.toPx()
                    val targetOffsetY = (-deltaPitchDeg * pxPerDeg)
                        .coerceIn(-72.dp.toPx(), 72.dp.toPx())
                    val targetOffsetX = (-rollDegrees * 1.4.dp.toPx())
                        .coerceIn(-36.dp.toPx(), 36.dp.toPx())
                    val targetCenter = Offset(
                        x = center.x + targetOffsetX,
                        y = center.y + targetOffsetY
                    )

                    drawLine(
                        color = palette.accentPrimary.copy(alpha = 0.40f),
                        start = center,
                        end = targetCenter,
                        strokeWidth = 1.dp.toPx()
                    )
                    drawCircle(
                        color = Color.White.copy(alpha = 0.72f),
                        radius = 3.dp.toPx(),
                        center = center
                    )
                    drawCircle(
                        color = palette.accentPrimary.copy(alpha = 0.85f),
                        radius = 12.dp.toPx(),
                        center = targetCenter,
                        style = Stroke(width = 1.5.dp.toPx())
                    )
                }
            }
        }

        AnimatedVisibility(
            visible = !badgeLabel.isNullOrBlank(),
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.TopCenter)
                .let { base -> if (applyTopInsetPadding) base.statusBarsPadding() else base }
                .padding(top = 64.dp, start = 20.dp, end = 20.dp)
        ) {
            val borderCol = if (isAngleMatched) {
                palette.accentPrimary.copy(alpha = 0.75f)
            } else {
                Color.White.copy(alpha = 0.18f)
            }
            val iconRes = when {
                isAngleMatched -> R.drawable.ic_check
                deltaPitchDeg > 0f -> R.drawable.ic_arrow_up
                deltaPitchDeg < 0f -> R.drawable.ic_arrow_down
                else -> R.drawable.ic_pose
            }
            ChamferedSurface(
                shape = PILL_SHAPE,
                color = Color.Black.copy(alpha = 0.58f),
                borderColor = borderCol,
                contentPadding = PaddingValues(horizontal = 13.dp, vertical = 5.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        painter = painterResource(id = iconRes),
                        contentDescription = badgeLabel,
                        tint = palette.accentPrimary,
                        modifier = Modifier.size(13.dp)
                    )
                    Text(
                        text = badgeLabel.orEmpty(),
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 11.5.sp,
                            lineHeight = 15.sp,
                            fontWeight = if (isAngleMatched) {
                                FontWeight.SemiBold
                            } else {
                                FontWeight.Medium
                            }
                        ),
                        color = if (isAngleMatched) palette.accentPrimary else palette.ivoryInk,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
    }
}

/**
 * Compact viewfinder pill button controlling continuous `"AI Tự Căn"` (auto-fill pose & camera
 * angle/zoom) plus 1-tap re-scan (`onClick`).
 */
@Composable
fun AiFindSpotButton(
    isAnalyzing: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    isAutoEnabled: Boolean = false,
    onToggleAuto: (() -> Unit)? = null
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val label = when {
        isAnalyzing -> "Đang căn..."
        isAutoEnabled -> "AI Tự Căn"
        else -> "AI Tìm Góc"
    }
    val borderAlpha = when {
        isAnalyzing -> 0.90f
        isAutoEnabled -> 0.80f
        else -> 0.35f
    }

    ChamferedSurface(
        shape = PILL_SHAPE,
        color = Color.Black.copy(alpha = 0.68f),
        borderColor = palette.accentPrimary.copy(alpha = borderAlpha),
        contentPadding = PaddingValues(horizontal = 9.dp, vertical = 5.dp),
        modifier = modifier
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp),
                modifier = Modifier.clickable(enabled = !isAnalyzing, onClick = onClick)
            ) {
                Icon(
                    painter = painterResource(id = R.drawable.ic_pose),
                    contentDescription = label,
                    tint = if (isAutoEnabled) {
                        palette.accentPrimary
                    } else {
                        palette.ivoryInk.copy(alpha = 0.85f)
                    },
                    modifier = Modifier.size(12.dp)
                )
                Text(
                    text = label,
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 11.sp,
                        lineHeight = 14.sp,
                        fontWeight = FontWeight.SemiBold
                    ),
                    color = if (isAutoEnabled) palette.accentPrimary else palette.ivoryInk,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            if (onToggleAuto != null) {
                Box(
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(
                            if (isAutoEnabled) {
                                palette.accentPrimary.copy(alpha = 0.22f)
                            } else {
                                Color.White.copy(alpha = 0.10f)
                            }
                        )
                        .clickable(onClick = onToggleAuto)
                        .padding(horizontal = 5.dp, vertical = 2.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = if (isAutoEnabled) "BẬT" else "TẮT",
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 9.sp,
                            lineHeight = 11.sp,
                            fontWeight = FontWeight.Bold
                        ),
                        color = if (isAutoEnabled) {
                            palette.accentPrimary
                        } else {
                            palette.ivoryInk.copy(alpha = 0.65f)
                        },
                        maxLines = 1
                    )
                }
            }
        }
    }
}

/**
 * Hidden developer HUD panel displaying real-time AI director telemetry in JetBrains Mono
 * tabular digits inside a `RoundedCornerShape(18.dp)` dark frosted studio sheet.
 */
@Composable
fun AiTelemetryDebugSheet(
    output: DirectorFrameOutput?,
    autoShutterStatus: AutoShutterStatus,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val scrollState = rememberScrollState()

    val rows = buildTelemetryRows(output = output, autoShutterStatus = autoShutterStatus)

    ChamferedSurface(
        modifier = modifier.widthIn(min = 260.dp, max = 360.dp),
        shape = DEBUG_SHEET_SHAPE,
        color = DEBUG_SHEET_COLOR,
        borderColor = Color.White.copy(alpha = 0.14f),
        contentPadding = PaddingValues(14.dp)
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "AI TELEMETRY",
                    style = textStyles.sectionLabel,
                    color = palette.accentPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                TigrisIconButton(
                    iconRes = R.drawable.ic_close,
                    contentDescription = "Close AI telemetry",
                    onClick = onDismiss,
                    pillSize = 28.dp,
                    iconSize = 15.dp,
                    inactiveContainerColor = Color.White.copy(alpha = 0.08f),
                    modifier = Modifier.size(32.dp)
                )
            }

            ChamferedDivider(modifier = Modifier.padding(vertical = 8.dp))

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(scrollState),
                verticalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                rows.forEach { row ->
                    TelemetryDebugRow(
                        label = row.label,
                        value = row.value,
                        valueColor = row.resolveValueColor(
                            defaultColor = palette.ivoryInk,
                            accentColor = palette.accentPrimary,
                            alertColor = palette.cinnabarAlert
                        )
                    )
                }
            }

            Spacer(modifier = Modifier.height(2.dp))
        }
    }
}

@Composable
private fun TelemetryDebugRow(label: String, value: String, valueColor: Color) {
    val palette = AtelierTheme.palette
    val monoStyle = AtelierTheme.textStyles.hudTelemetrySmall

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.Top
    ) {
        Text(
            text = label,
            style = monoStyle,
            color = palette.warmAsh,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(0.42f)
        )
        Text(
            text = value,
            style = monoStyle,
            color = valueColor,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.weight(0.58f)
        )
    }
}

internal enum class TelemetryTone {
    DEFAULT,
    HIGHLIGHT,
    ALERT
}

internal data class TelemetryRowSpec(
    val label: String,
    val value: String,
    val tone: TelemetryTone = TelemetryTone.DEFAULT
) {
    fun resolveValueColor(defaultColor: Color, accentColor: Color, alertColor: Color): Color =
        when (tone) {
            TelemetryTone.DEFAULT -> defaultColor
            TelemetryTone.HIGHLIGHT -> accentColor
            TelemetryTone.ALERT -> alertColor
        }
}

internal fun buildTelemetryRows(
    output: DirectorFrameOutput?,
    autoShutterStatus: AutoShutterStatus
): List<TelemetryRowSpec> {
    val modelValue = output?.let {
        "v${it.modelVersion} (${it.modelSource.name})"
    } ?: "--"
    val triageValue = output?.deadZoneTriageMode?.name ?: "--"
    val sceneValue = output?.let {
        "${it.topSceneId} (${formatScorePercent(it.topSceneScore)})"
    } ?: "--"
    val scaleValue = output?.let {
        "${it.shotScale.name} (${formatScorePercent(it.shotScaleScore)})"
    } ?: "--"
    val topPosesValue = output?.let {
        formatTopPoses(it.topPoseIds, it.topPoseScores)
    } ?: "--"
    val filterValue = output?.let {
        "${it.recommendedFilterId} (${formatScorePercent(it.recommendedFilterScore)})"
    } ?: "--"
    val matchValue = output?.let {
        formatScorePercent(it.poseMatchScore)
    } ?: "--"
    val deltasValue = output?.let {
        String.format(
            Locale.US,
            "%+.1f° / %+.1f° / %+.2f",
            it.deltaPitchDeg,
            it.deltaRollDeg,
            it.deltaZoomLog2
        )
    } ?: "--"
    val anchorValue = output?.anchor?.let {
        String.format(Locale.US, "(%.2f, %.2f, %.2f)", it.cx, it.cy, it.h)
    } ?: "--"
    val harmonyValue = output?.aestheticHarmony?.let { h ->
        val state = if (h.isPleasing) "THUAN_MAT" else "CLUTTER"
        "${h.harmonyScorePercent}% ($state · ${h.activeRule.name})"
    } ?: "--"
    val propValue = output?.let {
        val cxPart =
            it.verticalPropCx?.let { cx -> String.format(Locale.US, "x=%.2f", cx) } ?: "NONE"
        val lockTag = if (it.isWorldLocked) "LOCK" else "FREE"
        "${it.affordanceKind.name} ($lockTag) · $cxPart · obs=${formatScorePercent(
            it.obstacleCoverage
        )}"
    } ?: "--"
    val objectsValue = output?.perception?.detectedObjects?.take(3)?.joinToString(", ") {
        "${it.category} ${formatScorePercent(it.score)}"
    }?.ifEmpty { "NONE" } ?: "--"
    val lightingValue = output?.lightingReport?.let { rep ->
        String.format(
            Locale.US,
            "%s (%s) · EV %+.1f",
            rep.condition.name,
            rep.lightDirection.name,
            rep.recommendedEv
        )
    } ?: "--"
    val personsValue = output?.perception?.let {
        "${it.personCount} (faces=${it.detectedFaceCount})"
    } ?: "--"
    val eyesValue = output?.perception?.let {
        if (it.allEyesOpen) "OPEN" else "BLINK"
    } ?: "--"
    val palmValue = output?.perception?.let {
        val state = if (it.isOpenPalmDetected) "OPEN_PALM" else "NONE"
        "$state (${formatScorePercent(it.openPalmScore)})"
    } ?: "--"
    val autoShutterValue = buildString {
        append("${autoShutterStatus.mode.name} · ${autoShutterStatus.step.name}")
        autoShutterStatus.countdownNumber?.let { append(" ($it)") }
    }
    val latencyValue = output?.let {
        String.format(Locale.US, "%.1f ms", it.inferenceLatencyMs)
    } ?: "--"
    val fpsValue = output?.let {
        String.format(Locale.US, "%.1f", it.aiFps)
    } ?: "--"
    val thermalValue = output?.let {
        if (it.isThrottled) "THROTTLED" else "NORMAL"
    } ?: "--"

    return listOf(
        TelemetryRowSpec("MODEL", modelValue, TelemetryTone.HIGHLIGHT),
        TelemetryRowSpec(
            "TRIAGE",
            triageValue,
            when (output?.deadZoneTriageMode) {
                DeadZoneTriageMode.UNSHOOTABLE_BLOCKED -> TelemetryTone.ALERT

                DeadZoneTriageMode.GROUND_OVERHEAD_CREATIVE,
                DeadZoneTriageMode.SKY_LOW_ANGLE_CREATIVE,
                DeadZoneTriageMode.CRAMPED_CORNER_RESCUE -> TelemetryTone.HIGHLIGHT

                else -> TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec("SCENE", sceneValue),
        TelemetryRowSpec("SCALE", scaleValue),
        TelemetryRowSpec("TOP-3 POSES", topPosesValue),
        TelemetryRowSpec("FILTER", filterValue, TelemetryTone.HIGHLIGHT),
        TelemetryRowSpec(
            "MATCH %",
            matchValue,
            if ((output?.poseMatchScore ?: 0f) >= 0.75f) {
                TelemetryTone.HIGHLIGHT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec("ΔPITCH / ΔROLL / ΔZOOM", deltasValue),
        TelemetryRowSpec("ANCHOR (cx, cy, h)", anchorValue),
        TelemetryRowSpec(
            "HARMONY (1/3)",
            harmonyValue,
            if (output?.aestheticHarmony?.isPleasing == false) {
                TelemetryTone.ALERT
            } else {
                TelemetryTone.HIGHLIGHT
            }
        ),
        TelemetryRowSpec(
            "PROP / CLUTTER",
            propValue,
            if (output?.affordanceKind != null &&
                output.affordanceKind != AffordanceKind.FREE_STANDING
            ) {
                TelemetryTone.HIGHLIGHT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec("OBJECTS", objectsValue),
        TelemetryRowSpec(
            "LIGHTING / EV",
            lightingValue,
            if (output?.lightingReport?.condition != null &&
                output.lightingReport.condition != LightingCondition.BALANCED
            ) {
                TelemetryTone.HIGHLIGHT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec("PERSONS", personsValue),
        TelemetryRowSpec(
            "EYES",
            eyesValue,
            if (output?.perception?.allEyesOpen == false) {
                TelemetryTone.ALERT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec(
            "PALM",
            palmValue,
            if (output?.perception?.isOpenPalmDetected == true) {
                TelemetryTone.HIGHLIGHT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec(
            "AUTO-SHUTTER",
            autoShutterValue,
            if (autoShutterStatus.isTriggerFired) TelemetryTone.HIGHLIGHT else TelemetryTone.DEFAULT
        ),
        TelemetryRowSpec("LATENCY (ms)", latencyValue),
        TelemetryRowSpec("AI FPS", fpsValue),
        TelemetryRowSpec(
            "THERMAL",
            thermalValue,
            if (output?.isThrottled == true) TelemetryTone.ALERT else TelemetryTone.DEFAULT
        )
    )
}

private fun formatScorePercent(score: Float): String {
    val pct = (score.coerceIn(0f, 1f) * 100f).roundToInt()
    return "$pct%"
}

private fun formatTopPoses(poseIds: List<String>, poseScores: List<Float>): String {
    if (poseIds.isEmpty()) return "--"
    return poseIds.take(TOP_POSE_DISPLAY_COUNT).mapIndexed { index, poseId ->
        val score = poseScores.getOrNull(index)
        if (score != null) {
            "$poseId ${formatScorePercent(score)}"
        } else {
            poseId
        }
    }.joinToString(separator = ", ")
}
