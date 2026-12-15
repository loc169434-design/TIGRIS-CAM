package com.loctandev.tigriscam.ui.component

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.capture.MediaStorePhotoSaver
import com.loctandev.tigriscam.capture.PolaroidFrameRenderer
import com.loctandev.tigriscam.capture.PolaroidFrameStyle
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private val SHEET_BACKDROP = Color(0xF206070A)
private val PREVIEW_CARD_SHAPE = RoundedCornerShape(14.dp)
private val ACTION_PILL_SHAPE = RoundedCornerShape(50)
private const val PREVIEW_MAX_EDGE_PX = 1280

/**
 * Compact viewfinder pill toggling live Polaroid frame mode & optional Partner Angle Lock.
 */
@Composable
fun PolaroidAndPartnerLockPills(
    polaroidStyle: PolaroidFrameStyle,
    showPartnerLockButton: Boolean,
    isPartnerLocked: Boolean,
    onCyclePolaroid: () -> Unit,
    onTogglePartnerLock: () -> Unit,
    modifier: Modifier = Modifier
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val isPolaroidActive = polaroidStyle != PolaroidFrameStyle.NONE

    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(5.dp),
        horizontalAlignment = Alignment.Start
    ) {
        if (showPartnerLockButton) {
            Surface(
                onClick = onTogglePartnerLock,
                shape = ACTION_PILL_SHAPE,
                color = if (isPartnerLocked) {
                    Color(0xFF1E3A2F).copy(alpha = 0.88f)
                } else {
                    Color.Black.copy(alpha = 0.48f)
                },
                border = BorderStroke(
                    width = 0.75.dp,
                    color = if (isPartnerLocked) {
                        Color(0xFF34C78A)
                    } else {
                        Color.White.copy(alpha = 0.16f)
                    }
                )
            ) {
                Text(
                    text = if (isPartnerLocked) "🔒 Đã khóa góc" else "🔓 Giao máy",
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 11.sp,
                        lineHeight = 14.sp,
                        fontWeight = if (isPartnerLocked) {
                            FontWeight.SemiBold
                        } else {
                            FontWeight.Medium
                        }
                    ),
                    color = if (isPartnerLocked) Color(0xFF5CE0A8) else palette.ivoryInk,
                    maxLines = 1,
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
                )
            }
        }

        Surface(
            onClick = onCyclePolaroid,
            shape = ACTION_PILL_SHAPE,
            color = if (isPolaroidActive) {
                palette.accentPrimary.copy(alpha = 0.22f)
            } else {
                Color.Black.copy(alpha = 0.48f)
            },
            border = BorderStroke(
                width = 0.75.dp,
                color = if (isPolaroidActive) {
                    palette.accentPrimary.copy(alpha = 0.85f)
                } else {
                    Color.White.copy(alpha = 0.16f)
                }
            )
        ) {
            Text(
                text = "▣ ${polaroidStyle.shortBadgeVi}",
                style = textStyles.vietnameseDirection.copy(
                    fontSize = 11.sp,
                    lineHeight = 14.sp,
                    fontWeight = if (isPolaroidActive) FontWeight.SemiBold else FontWeight.Medium
                ),
                color = if (isPolaroidActive) palette.accentPrimary else palette.ivoryInk,
                maxLines = 1,
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp)
            )
        }
    }
}

/**
 * Viewfinder guidance pill shown when [isPartnerLocked] is active so a partner holding the phone
 * simply aligns the angle and presses the shutter without touching pose/filter menus.
 */
@Composable
fun PartnerLockGuidanceBanner(
    isAngleAligned: Boolean,
    deltaPitchFromLockDeg: Float,
    modifier: Modifier = Modifier
) {
    val textStyles = AtelierTheme.textStyles
    val bannerText = when {
        isAngleAligned -> "✓ Đúng góc đã khóa · Đưa người vào khung & bấm chụp!"
        deltaPitchFromLockDeg > 3.5f -> "🔒 Góc đã khóa · Hạ nhẹ máy xuống cho khớp góc mẫu chọn"
        deltaPitchFromLockDeg < -3.5f -> "🔒 Góc đã khóa · Ngẩng nhẹ máy lên cho khớp góc mẫu chọn"
        else -> "🔒 Góc đã khóa · Giữ máy cân bằng rồi bấm chụp!"
    }
    val borderColor = if (isAngleAligned) Color(0xFF34C78A) else Color(0xFFF5C451)
    val textColor = if (isAngleAligned) Color(0xFF5CE0A8) else Color(0xFFFFD670)

    Box(
        modifier = modifier
            .clip(ACTION_PILL_SHAPE)
            .background(Color(0xD90A0C10))
            .border(0.85.dp, borderColor.copy(alpha = 0.82f), ACTION_PILL_SHAPE)
            .padding(horizontal = 14.dp, vertical = 7.dp)
    ) {
        Text(
            text = bannerText,
            style = textStyles.vietnameseDirection.copy(
                fontSize = 12.sp,
                lineHeight = 16.sp,
                fontWeight = FontWeight.SemiBold
            ),
            color = textColor,
            maxLines = 1
        )
    }
}

/**
 * Full-screen in-app instant photo review & Polaroid Instant Film Studio overlay.
 */
@Composable
fun QuickPolaroidReviewSheet(
    photoUri: String?,
    fallbackBitmap: Bitmap?,
    selectedStyle: PolaroidFrameStyle,
    showDateStamp: Boolean,
    onSelectStyle: (PolaroidFrameStyle) -> Unit,
    onToggleDateStamp: () -> Unit,
    onPolaroidSaved: (savedUri: String, displayName: String) -> Unit,
    onOpenSystemGallery: () -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val scope = rememberCoroutineScope()
    var isSaving by remember { mutableStateOf(false) }

    val baseBitmap by produceState<Bitmap?>(
        initialValue = fallbackBitmap,
        photoUri,
        fallbackBitmap,
        context
    ) {
        value = withContext(Dispatchers.IO) {
            decodePreviewSourceBitmap(context, photoUri) ?: fallbackBitmap
        }
    }

    val renderedPreview by produceState<ImageBitmap?>(
        initialValue = null,
        baseBitmap,
        selectedStyle,
        showDateStamp
    ) {
        val src = baseBitmap
        value = if (src == null) {
            null
        } else {
            withContext(Dispatchers.Default) {
                val activeStyle = if (selectedStyle == PolaroidFrameStyle.NONE) {
                    PolaroidFrameStyle.CLASSIC_CREAM
                } else {
                    selectedStyle
                }
                PolaroidFrameRenderer.renderPolaroidBitmap(
                    source = src,
                    style = activeStyle,
                    showDateStamp = showDateStamp
                ).asImageBitmap()
            }
        }
    }

    val effectiveStyle = if (selectedStyle == PolaroidFrameStyle.NONE) {
        PolaroidFrameStyle.CLASSIC_CREAM
    } else {
        selectedStyle
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(SHEET_BACKDROP)
            .statusBarsPadding()
            .navigationBarsPadding()
            .clickable(enabled = true, onClick = {})
            .padding(horizontal = 16.dp, vertical = 12.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "POLAROID STUDIO",
                style = textStyles.vietnameseDirection.copy(
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.4.sp
                ),
                color = palette.accentPrimary
            )

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (photoUri != null) {
                    Surface(
                        onClick = onOpenSystemGallery,
                        shape = CircleShape,
                        color = Color(0xFF1A1C23),
                        border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.14f))
                    ) {
                        Text(
                            text = "Album",
                            style = textStyles.vietnameseDirection.copy(
                                fontSize = 12.sp,
                                fontWeight = FontWeight.Medium
                            ),
                            color = palette.ivoryInk,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                        )
                    }
                }
                Surface(
                    onClick = onDismiss,
                    shape = CircleShape,
                    color = Color(0xFF1A1C23),
                    border = BorderStroke(0.75.dp, Color.White.copy(alpha = 0.16f))
                ) {
                    Text(
                        text = "✕ Đóng",
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.sp,
                            fontWeight = FontWeight.SemiBold
                        ),
                        color = palette.ivoryInk,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(PREVIEW_CARD_SHAPE)
                .background(Color(0xFF0E1015))
                .padding(14.dp),
            contentAlignment = Alignment.Center
        ) {
            val preview = renderedPreview
            if (preview != null) {
                Image(
                    bitmap = preview,
                    contentDescription = "Polaroid preview",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize()
                )
            } else {
                Text(
                    text = "Chưa có ảnh — bấm nút chụp để tạo ảnh Polaroid",
                    style = textStyles.vietnameseDirection.copy(fontSize = 13.sp),
                    color = palette.warmAsh
                )
            }
        }

        Spacer(modifier = Modifier.height(14.dp))

        LazyRow(
            modifier = Modifier.fillMaxWidth(),
            contentPadding = PaddingValues(horizontal = 4.dp),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            val frameChoices = PolaroidFrameStyle.entries.filter {
                it != PolaroidFrameStyle.NONE
            }
            items(items = frameChoices, key = { it.name }) { styleOption ->
                val isSelected = styleOption == effectiveStyle
                Surface(
                    onClick = { onSelectStyle(styleOption) },
                    shape = CircleShape,
                    color = if (isSelected) {
                        palette.accentPrimary.copy(alpha = 0.20f)
                    } else {
                        Color(0xFF161820)
                    },
                    border = BorderStroke(
                        width = 1.dp,
                        color = if (isSelected) {
                            palette.accentPrimary
                        } else {
                            Color.White.copy(alpha = 0.12f)
                        }
                    )
                ) {
                    Text(
                        text = styleOption.titleVi,
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.sp,
                            fontWeight = if (isSelected) FontWeight.SemiBold else FontWeight.Medium
                        ),
                        color = if (isSelected) palette.accentPrimary else palette.ivoryInk,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                    )
                }
            }

            item(key = "date_stamp_toggle") {
                Surface(
                    onClick = onToggleDateStamp,
                    shape = CircleShape,
                    color = if (showDateStamp) {
                        Color(0xFF2D2110)
                    } else {
                        Color(0xFF161820)
                    },
                    border = BorderStroke(
                        width = 1.dp,
                        color = if (showDateStamp) {
                            Color(0xFFFFA534)
                        } else {
                            Color.White.copy(alpha = 0.12f)
                        }
                    )
                ) {
                    Text(
                        text = if (showDateStamp) "Dấu ngày: BẬT" else "Dấu ngày: TẮT",
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium
                        ),
                        color = if (showDateStamp) Color(0xFFFFB85C) else palette.warmAsh,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(14.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .clip(ACTION_PILL_SHAPE)
                    .background(
                        if (baseBitmap != null && !isSaving) {
                            palette.accentPrimary
                        } else {
                            Color(0xFF2A2D36)
                        }
                    )
                    .clickable(
                        enabled = baseBitmap != null && !isSaving,
                        role = Role.Button
                    ) {
                        val src = baseBitmap ?: return@clickable
                        isSaving = true
                        scope.launch {
                            val savedResult = withContext(Dispatchers.IO) {
                                runCatching {
                                    val framed = PolaroidFrameRenderer.renderPolaroidBitmap(
                                        source = src,
                                        style = effectiveStyle,
                                        showDateStamp = showDateStamp
                                    )
                                    try {
                                        val processed =
                                            PolaroidFrameRenderer.encodeBitmapToProcessedPhoto(
                                                bitmap = framed
                                            )
                                        MediaStorePhotoSaver(context.applicationContext).save(
                                            photo = processed,
                                            filePrefix = "TIGRIS_POLAROID"
                                        )
                                    } finally {
                                        framed.recycle()
                                    }
                                }.getOrNull()
                            }
                            isSaving = false
                            if (savedResult != null) {
                                onPolaroidSaved(
                                    savedResult.uri.toString(),
                                    savedResult.displayName
                                )
                            }
                        }
                    }
                    .padding(vertical = 13.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = if (isSaving) "Đang xuất Polaroid..." else "Lưu ảnh Polaroid",
                    style = textStyles.vietnameseDirection.copy(
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold
                    ),
                    color = Color(0xFF0A0B0E)
                )
            }

            if (photoUri != null) {
                Box(
                    modifier = Modifier
                        .clip(ACTION_PILL_SHAPE)
                        .background(Color(0xFF1A1D26))
                        .border(0.75.dp, Color.White.copy(alpha = 0.16f), ACTION_PILL_SHAPE)
                        .clickable(role = Role.Button) {
                            sharePhotoUri(context, photoUri)
                        }
                        .padding(horizontal = 20.dp, vertical = 13.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "Chia sẻ",
                        style = textStyles.vietnameseDirection.copy(
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold
                        ),
                        color = palette.ivoryInk
                    )
                }
            }
        }
    }
}

private fun decodePreviewSourceBitmap(context: Context, uriString: String?): Bitmap? {
    if (uriString.isNullOrBlank()) return null
    return runCatching {
        val uri = Uri.parse(uriString)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, bounds)
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return@runCatching null
        var sample = 1
        while (
            bounds.outWidth / (sample * 2) >= PREVIEW_MAX_EDGE_PX ||
            bounds.outHeight / (sample * 2) >= PREVIEW_MAX_EDGE_PX
        ) {
            sample *= 2
        }
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        context.contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, decodeOpts)
        }
    }.getOrNull()
}

private fun sharePhotoUri(context: Context, uriString: String) {
    runCatching {
        val uri = Uri.parse(uriString)
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "image/jpeg"
            putExtra(Intent.EXTRA_STREAM, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        val chooser = Intent.createChooser(shareIntent, "Chia sẻ ảnh TIGRIS CAM").apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        context.startActivity(chooser)
    }
}
