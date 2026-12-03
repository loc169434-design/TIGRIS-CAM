package com.loctandev.tigriscam.ui.component

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.R
import com.loctandev.tigriscam.ai.AutoShutterStatus
import com.loctandev.tigriscam.ai.DirectorFrameOutput
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

private const val PITCH_GUIDANCE_THRESHOLD_DEG = 4.5f
private const val PILL_SURFACE_ALPHA = 0.90f
private const val SHEET_SURFACE_ALPHA = 0.94f
private val PILL_ICON_SIZE = 16.dp
private const val TOP_POSE_DISPLAY_COUNT = 3

/**
 * Pure visual Vietnamese pitch correction pill shown when `abs(deltaPitchDeg) > 4.5f`.
 * Displays no numbers — only directional arrow + concise Vietnamese instruction.
 */
@Composable
fun PitchGuidancePill(deltaPitchDeg: Float, modifier: Modifier = Modifier) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles

    var lastRaiseDirection by remember { mutableStateOf(true) }
    val isVisible = abs(deltaPitchDeg) > PITCH_GUIDANCE_THRESHOLD_DEG
    if (isVisible) {
        lastRaiseDirection = deltaPitchDeg > PITCH_GUIDANCE_THRESHOLD_DEG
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
                color = palette.deepSlate.copy(alpha = PILL_SURFACE_ALPHA),
                borderColor = palette.hairlineBorder,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 7.dp)
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(7.dp)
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
                            fontSize = 13.sp,
                            lineHeight = 17.sp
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
 * Hidden developer HUD panel displaying real-time AI director telemetry in JetBrains Mono
 * tabular digits inside a dark Hắc Hổ chamfered container.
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
        color = palette.obsidian.copy(alpha = SHEET_SURFACE_ALPHA),
        borderColor = palette.hairlineBorder,
        contentPadding = PaddingValues(12.dp)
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
                    modifier = Modifier.size(32.dp)
                )
            }

            ChamferedDivider(modifier = Modifier.padding(vertical = 6.dp))

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(scrollState),
                verticalArrangement = Arrangement.spacedBy(4.dp)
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

private enum class TelemetryTone {
    DEFAULT,
    HIGHLIGHT,
    ALERT
}

private data class TelemetryRowSpec(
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

private fun buildTelemetryRows(
    output: DirectorFrameOutput?,
    autoShutterStatus: AutoShutterStatus
): List<TelemetryRowSpec> {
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
        TelemetryRowSpec("SCENE", sceneValue),
        TelemetryRowSpec("SCALE", scaleValue),
        TelemetryRowSpec("TOP-3 POSES", topPosesValue),
        TelemetryRowSpec("FILTER", filterValue, TelemetryTone.HIGHLIGHT),
        TelemetryRowSpec(
            "MATCH %",
            matchValue,
            if ((output?.poseMatchScore ?: 0f) >=
                0.75f
            ) {
                TelemetryTone.HIGHLIGHT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec("ΔPITCH / ΔROLL / ΔZOOM", deltasValue),
        TelemetryRowSpec("ANCHOR (cx, cy, h)", anchorValue),
        TelemetryRowSpec("PERSONS", personsValue),
        TelemetryRowSpec(
            "EYES",
            eyesValue,
            if (output?.perception?.allEyesOpen ==
                false
            ) {
                TelemetryTone.ALERT
            } else {
                TelemetryTone.DEFAULT
            }
        ),
        TelemetryRowSpec(
            "PALM",
            palmValue,
            if (output?.perception?.isOpenPalmDetected ==
                true
            ) {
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
