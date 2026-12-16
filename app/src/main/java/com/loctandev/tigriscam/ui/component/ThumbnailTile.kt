package com.loctandev.tigriscam.ui.component

import androidx.annotation.DrawableRes
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.loctandev.tigriscam.ui.theme.AtelierTheme
import java.util.Locale

private val TILE_CARD_WIDTH = 56.dp
private val TILE_CARD_HEIGHT = 70.dp
private val TILE_COLUMN_WIDTH = 76.dp
private val TILE_SHAPE = RoundedCornerShape(12.dp)
private val TILE_CARD_SURFACE = Color(0xFF14161B)
private val TILE_DARK_BOTTOM = Color(0xFF0B0C10)
private val TILE_SELECTED_BORDER_WIDTH = 1.75.dp
private val TILE_UNSELECTED_BORDER_WIDTH = 0.75.dp
private val TILE_PLACEHOLDER_ICON_SIZE = 22.dp
private val TILE_AI_BADGE_SIZE = 14.dp
private val TILE_AI_DOT_SIZE = 6.dp
private val TILE_AI_BADGE_PADDING = 4.dp
private const val SELECTED_CARD_SCALE = 1.04f
private const val MAX_COMPACT_LABEL_LENGTH = 12

private val FILM_SUFFIXES = listOf(
    " 800T",
    " 500T",
    " 400H",
    " 600",
    " 400",
    " 200",
    " 160",
    " 100",
    " Velvet",
    " Noir"
)

private val EXACT_VIETNAMESE_OVERRIDES = mapOf(
    "Ngồi thả chân" to "Thả chân",
    "Ngồi bậc thềm" to "Bậc thềm",
    "Nhóm ngồi bàn" to "Nhóm bàn",
    "Tựa gốc cây / cột" to "Tựa gốc cây",
    "Tựa cột / gốc cây" to "Tựa cột phố",
    "Sải bước góc thấp" to "Sải góc thấp",
    "Bước dài góc thấp" to "Nam góc thấp",
    "Vươn tay chiều sâu" to "Vươn tay POV",
    "Ngước nhìn góc cao" to "Góc cao Y2K",
    "Tựa tường chiều sâu" to "Tựa tường",
    "Nắm tay dẫn lối" to "Đôi dẫn lối",
    "Tựa khung cửa" to "Tựa cửa quán",
    "Đọc sách cafe" to "Đọc sách",
    "Chống tay cửa sổ" to "Bên cửa sổ",
    "Bước qua đường" to "Qua vạch phố",
    "Nam qua đường" to "Nam qua phố",
    "Dáng OOTD phố" to "OOTD phố",
    "Khoác áo qua vai" to "Áo vắt vai",
    "Tựa tường bắt chéo" to "Chéo chân",
    "Khoanh tay nam" to "Khoanh tay",
    "Chân dung bên hoa" to "Cận bên hoa",
    "Ngồi bậc ôm gối" to "Ngồi bậc cao",
    "Đón gió tầng cao" to "Đón gió",
    "Nam sân thượng" to "Nam tầng cao",
    "Giữ vành mũ gió" to "Giữ nón gió",
    "Ngồi ghế duỗi chân" to "Duỗi chân",
    "Nam ngồi xổm cool" to "Ngồi street",
    "Chụp gương OOTD" to "Gương OOTD",
    "Nam chụp gương" to "Nam soi gương",
    "Nhóm đội hình V" to "Nhóm chữ V",
    "Tựa hông ô tô" to "Tựa ô tô",
    "Đứng bên xe đạp hoa" to "Bên xe đạp",
    "Nam tựa ô tô" to "Nam tựa xe",
    "Nam bên kính xe" to "Bên kính xe",
    "Nam ngồi bàn cafe" to "Nam bàn cafe",
    "Nam ghế cóc cafe" to "Nam ghế cóc",
    "Nữ ghế cóc cafe" to "Ghế cóc cafe",
    "Tựa lan can biển" to "Lan can biển",
    "Bước bậc ngoái lại" to "Bước lên bậc",
    "Nép gốc cây nắng" to "Nép gốc cây",
    "Đôi tựa bên ô tô" to "Đôi bên ô tô",
    "Đôi trò chuyện cafe" to "Đôi bàn cafe",
    "Đôi chụp gương OOTD" to "Đôi gương",
    "Nhóm ngồi bậc thang" to "Nhóm bậc cao",
    "Đứng trước gương" to "Trước gương",
    "Nam đứng trước gương" to "Nam gương",
    "Đôi đứng trước gương" to "Đôi gương xa",
    "Đứng cạnh xe máy" to "Đứng bên xe",
    "Nam đứng bên xe" to "Nam bên xe",
    "Dáng đứng sân vườn" to "Sân vườn",
    "Đôi ngồi ghế cóc" to "Đôi ghế cóc",
    "Nhóm sân vườn cafe" to "Sân cafe",
    "Hội An Amber" to "Hội An",
    "Okinawa Blue" to "Okinawa",
    "Bên cây thông Noel" to "Cây thông",
    "Nâng cốc lễ hội" to "Cốc lễ hội",
    "Đôi đêm Giáng Sinh" to "Đôi Noel",
    "Nhóm tiệc lễ hội" to "Tiệc lễ hội",
    "Áo dài chạm hoa" to "Áo dài hoa",
    "Áo dài dạo xuân" to "Áo dài dạo",
    "Áo dài thưởng trà" to "Áo dài trà",
    "Nam áo dài Tết" to "Nam áo dài",
    "Đôi áo dài xuân" to "Đôi áo dài",
    "Dạo sóng biển" to "Dạo sóng",
    "Đôi dạo bờ biển" to "Đôi bờ biển",
    "Chụp giày & bóng nắng" to "Giày & bóng",
    "Mũi giày đôi chạm nhau" to "Mũi giày đôi",
    "Vòng tròn giày nhóm" to "Vòng giày",
    "Ngước trời chạm nắng" to "Ngước nắng"
)

/**
 * Formats pose and film filter names into crisp, natural `<= 12`-char card titles so 3:4 portrait
 * studio cards never suffer mid-word `"..."` truncation (e.g. `"Chống cằm"`, `"Góc nghiêng"`,
 * `"Vuốt tóc"`, `"Saigon Dusk"`, `"Tiger Gold"`, `"Portra"`, `"CineStill"`, `"Fuji Jade"`,
 * `"Obsidian"`).
 */
internal fun formatCompactCardLabel(rawLabel: String): String {
    var text = rawLabel.trim()
    if (text.isEmpty()) return text

    EXACT_VIETNAMESE_OVERRIDES[text]?.let { return it }

    // Film stock middle & trailing token cleanups
    if (text.contains(" Classic ", ignoreCase = true)) {
        text = text.replace(Regex("(?i)\\s+Classic\\s+"), " ")
    }
    for (suffix in FILM_SUFFIXES) {
        if (text.endsWith(suffix, ignoreCase = true) && text.length > suffix.length) {
            text = text.dropLast(suffix.length).trim()
            break
        }
    }

    // Concise Vietnamese pose cleanups
    if (text.startsWith("Chân dung ", ignoreCase = true) && text.length > "Chân dung ".length) {
        text = text.drop("Chân dung ".length).trim().capitalizeFirstVietnamese()
    }
    if (text.endsWith(" bàn cafe", ignoreCase = true) && text.length > " bàn cafe".length) {
        text = text.dropLast(" bàn cafe".length).trim()
    }
    if (text.length > MAX_COMPACT_LABEL_LENGTH &&
        text.startsWith("Tựa lan can ", ignoreCase = true)
    ) {
        text = text.drop("Tựa lan can ".length).trim().capitalizeFirstVietnamese()
    }
    if (text.length > MAX_COMPACT_LABEL_LENGTH && text.startsWith("Cặp ", ignoreCase = true)) {
        text = text.drop("Cặp ".length).trim().capitalizeFirstVietnamese()
    }

    // Word-boundary fallback for any future long OTA filter/pose name
    if (text.length > MAX_COMPACT_LABEL_LENGTH && text.contains(' ')) {
        val words = text.split(Regex("\\s+"))
        val compact = StringBuilder()
        for (word in words) {
            val candidateLength = if (compact.isEmpty()) {
                word.length
            } else {
                compact.length + 1 +
                    word.length
            }
            if (candidateLength <= MAX_COMPACT_LABEL_LENGTH) {
                if (compact.isNotEmpty()) compact.append(' ')
                compact.append(word)
            } else {
                break
            }
        }
        if (compact.isNotEmpty()) {
            text = compact.toString()
        }
    }

    return text
}

private fun String.capitalizeFirstVietnamese(): String = replaceFirstChar { ch ->
    if (ch.isLowerCase()) ch.titlecase(Locale.forLanguageTag("vi")) else ch.toString()
}

/**
 * Xingtu / Dazz Cam inspired `56.dp × 70.dp` 3:4 portrait preview card (`72.dp` column width)
 * for pose silhouettes and film LUT previews.
 */
@Composable
fun ThumbnailTile(
    image: ImageBitmap?,
    label: String,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    @DrawableRes placeholderIconRes: Int? = null,
    imageTint: Color? = null,
    darkBackdrop: Boolean = false,
    isAiRecommended: Boolean = false
) {
    val palette = AtelierTheme.palette
    val textStyles = AtelierTheme.textStyles
    val hapticsEnabled = AtelierTheme.config.hapticsEnabled
    val hapticFeedback = LocalHapticFeedback.current

    val cardScale by animateFloatAsState(
        targetValue = if (selected) SELECTED_CARD_SCALE else 1f,
        animationSpec = spring(stiffness = 620f),
        label = "thumbnail_card_scale"
    )

    val borderColor = if (selected) {
        palette.accentPrimary
    } else {
        Color.White.copy(alpha = 0.14f)
    }
    val borderWidth = if (selected) TILE_SELECTED_BORDER_WIDTH else TILE_UNSELECTED_BORDER_WIDTH
    val labelColor = if (selected) palette.accentPrimary else palette.warmAsh
    val compactLabel = formatCompactCardLabel(label)

    val backdropBrush = if (darkBackdrop) {
        Brush.verticalGradient(colors = listOf(TILE_CARD_SURFACE, TILE_DARK_BOTTOM))
    } else {
        Brush.verticalGradient(colors = listOf(TILE_CARD_SURFACE, TILE_CARD_SURFACE))
    }

    Column(
        modifier = modifier
            .width(TILE_COLUMN_WIDTH)
            .clickable(role = Role.Button) {
                if (hapticsEnabled) {
                    hapticFeedback.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                }
                onClick()
            },
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(
            modifier = Modifier
                .size(width = TILE_CARD_WIDTH, height = TILE_CARD_HEIGHT)
                .graphicsLayer {
                    scaleX = cardScale
                    scaleY = cardScale
                }
                .clip(TILE_SHAPE)
                .background(backdropBrush)
                .border(borderWidth, borderColor, TILE_SHAPE),
            contentAlignment = Alignment.Center
        ) {
            when {
                image != null -> {
                    Image(
                        bitmap = image,
                        contentDescription = label,
                        contentScale = if (darkBackdrop) ContentScale.Fit else ContentScale.Crop,
                        colorFilter = imageTint?.let { ColorFilter.tint(it) },
                        modifier = if (darkBackdrop) {
                            Modifier
                                .fillMaxSize()
                                .padding(horizontal = 6.dp, vertical = 6.dp)
                        } else {
                            Modifier.fillMaxSize()
                        }
                    )
                }

                placeholderIconRes != null -> {
                    Icon(
                        painter = painterResource(id = placeholderIconRes),
                        contentDescription = label,
                        tint = imageTint
                            ?: if (selected) {
                                palette.accentPrimary
                            } else {
                                palette.ivoryInk.copy(alpha = 0.78f)
                            },
                        modifier = Modifier.size(TILE_PLACEHOLDER_ICON_SIZE)
                    )
                }
            }

            if (isAiRecommended) {
                Box(
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(top = TILE_AI_BADGE_PADDING, end = TILE_AI_BADGE_PADDING)
                        .size(TILE_AI_BADGE_SIZE)
                        .clip(CircleShape)
                        .background(Color.Black.copy(alpha = 0.62f))
                        .border(0.5.dp, Color.White.copy(alpha = 0.16f), CircleShape),
                    contentAlignment = Alignment.Center
                ) {
                    Box(
                        modifier = Modifier
                            .size(TILE_AI_DOT_SIZE)
                            .background(color = palette.accentPrimary, shape = CircleShape)
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(6.dp))

        Text(
            text = compactLabel,
            style = textStyles.vietnameseDirection.copy(
                fontSize = 11.sp,
                lineHeight = 14.sp,
                letterSpacing = 0.sp,
                fontWeight = if (selected) FontWeight.Medium else FontWeight.Normal
            ),
            color = labelColor,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center
        )
    }
}
