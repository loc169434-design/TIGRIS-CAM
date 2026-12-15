package com.loctandev.tigriscam.capture

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Curated instant-film Polaroid frame stocks supported by TIGRIS CAM.
 */
enum class PolaroidFrameStyle(
    val shortBadgeVi: String,
    val titleVi: String,
    val filmSignature: String
) {
    NONE(
        shortBadgeVi = "Polaroid",
        titleVi = "Ảnh gốc",
        filmSignature = ""
    ),
    CLASSIC_CREAM(
        shortBadgeVi = "Kem 600",
        titleVi = "Kem Cổ Điển",
        filmSignature = "TIGRIS 600 · INSTANT FILM"
    ),
    OBSIDIAN_GOLD(
        shortBadgeVi = "Đen Vàng",
        titleVi = "Đen Chỉ Vàng",
        filmSignature = "TIGRIS ATELIER · GOLD 200"
    ),
    INSTAX_MINI(
        shortBadgeVi = "Instax",
        titleVi = "Instax Trắng",
        filmSignature = "INSTAX MINI · ISO 800"
    ),
    HOLIDAY_IVORY(
        shortBadgeVi = "Lễ Hội",
        titleVi = "Ngà Noel & Tết",
        filmSignature = "SEASONAL EDITION · 400H"
    );

    fun nextStyle(): PolaroidFrameStyle {
        val all = entries
        return all[(ordinal + 1) % all.size]
    }
}

/**
 * Deterministic pixel geometry for a [PolaroidFrameStyle] print around a source photo.
 */
data class PolaroidLayoutSpec(
    val canvasWidth: Int,
    val canvasHeight: Int,
    val photoLeft: Int,
    val photoTop: Int,
    val photoRight: Int,
    val photoBottom: Int,
    val outerCornerRadiusPx: Float,
    val innerCornerRadiusPx: Float,
    val dateStampRightPx: Float,
    val dateStampBaselineYPx: Float,
    val dateStampTextSizePx: Float,
    val captionCenterXPx: Float,
    val captionBaselineYPx: Float,
    val captionTextSizePx: Float
) {
    val photoWidth: Int
        get() = photoRight - photoLeft

    val photoHeight: Int
        get() = photoBottom - photoTop
}

/**
 * Pure JVM geometry & retro quartz date formatting math for unit testing and full-res export.
 */
object PolaroidGeometry {
    private const val CLASSIC_SIDE_RATIO = 0.068f
    private const val CLASSIC_TOP_RATIO = 0.068f
    private const val CLASSIC_CHIN_RATIO = 0.225f
    private const val INSTAX_SIDE_RATIO = 0.076f
    private const val INSTAX_TOP_RATIO = 0.074f
    private const val INSTAX_CHIN_RATIO = 0.195f
    private const val QUARTZ_DATE_PATTERN = "''yy MM dd"

    fun computeLayout(
        photoWidth: Int,
        photoHeight: Int,
        style: PolaroidFrameStyle
    ): PolaroidLayoutSpec {
        require(photoWidth > 0 && photoHeight > 0) {
            "Photo dimensions must be positive: ${photoWidth}x$photoHeight"
        }
        if (style == PolaroidFrameStyle.NONE) {
            return PolaroidLayoutSpec(
                canvasWidth = photoWidth,
                canvasHeight = photoHeight,
                photoLeft = 0,
                photoTop = 0,
                photoRight = photoWidth,
                photoBottom = photoHeight,
                outerCornerRadiusPx = 0f,
                innerCornerRadiusPx = 0f,
                dateStampRightPx = photoWidth * 0.94f,
                dateStampBaselineYPx = photoHeight * 0.95f,
                dateStampTextSizePx = min(photoWidth, photoHeight) * 0.032f,
                captionCenterXPx = photoWidth * 0.5f,
                captionBaselineYPx = photoHeight.toFloat(),
                captionTextSizePx = 0f
            )
        }

        val shortEdge = min(photoWidth, photoHeight).toFloat()
        val isInstax = style == PolaroidFrameStyle.INSTAX_MINI
        val sidePad =
            max(
                12,
                (shortEdge * if (isInstax) INSTAX_SIDE_RATIO else CLASSIC_SIDE_RATIO).roundToInt()
            )
        val topPad =
            max(
                12,
                (shortEdge * if (isInstax) INSTAX_TOP_RATIO else CLASSIC_TOP_RATIO).roundToInt()
            )
        val bottomChin = max(
            36,
            (
                shortEdge *
                    if (isInstax) INSTAX_CHIN_RATIO else CLASSIC_CHIN_RATIO
                ).roundToInt()
        )

        val canvasW = photoWidth + sidePad * 2
        val canvasH = photoHeight + topPad + bottomChin
        val pLeft = sidePad
        val pTop = topPad
        val pRight = pLeft + photoWidth
        val pBottom = pTop + photoHeight

        val outerRadius = if (isInstax) shortEdge * 0.036f else shortEdge * 0.012f
        val innerRadius = if (isInstax) shortEdge * 0.018f else shortEdge * 0.004f
        val dateSize = max(14f, shortEdge * 0.031f)
        val captionSize = max(12f, shortEdge * 0.022f)

        return PolaroidLayoutSpec(
            canvasWidth = canvasW,
            canvasHeight = canvasH,
            photoLeft = pLeft,
            photoTop = pTop,
            photoRight = pRight,
            photoBottom = pBottom,
            outerCornerRadiusPx = outerRadius,
            innerCornerRadiusPx = innerRadius,
            dateStampRightPx = pRight - shortEdge * 0.038f,
            dateStampBaselineYPx = pBottom - shortEdge * 0.038f,
            dateStampTextSizePx = dateSize,
            captionCenterXPx = canvasW * 0.5f,
            captionBaselineYPx = pBottom + bottomChin * 0.58f,
            captionTextSizePx = captionSize
        )
    }

    /**
     * Formats [timestampMillis] as an authentic 1990s quartz camera date burn (e.g. `'26 12 24`).
     */
    fun formatRetroDateStamp(timestampMillis: Long): String {
        val formatter = SimpleDateFormat(QUARTZ_DATE_PATTERN, Locale.US)
        return formatter.format(Date(timestampMillis))
    }
}

/**
 * Renders high-resolution instant-film Polaroid frames around processed TIGRIS CAM photos.
 */
object PolaroidFrameRenderer {
    private const val PAPER_CREAM_TOP = 0xFFF7F3E9.toInt()
    private const val PAPER_CREAM_BOTTOM = 0xFFEDE7D8.toInt()
    private const val PAPER_OBSIDIAN_TOP = 0xFF14161D.toInt()
    private const val PAPER_OBSIDIAN_BOTTOM = 0xFF0B0C10.toInt()
    private const val PAPER_INSTAX_TOP = 0xFFFCFDFE.toInt()
    private const val PAPER_INSTAX_BOTTOM = 0xFFF2F4F8.toInt()
    private const val PAPER_HOLIDAY_TOP = 0xFFFAF4E6.toInt()
    private const val PAPER_HOLIDAY_BOTTOM = 0xFFF0E6D1.toInt()

    private const val GOLD_FOIL_COLOR = 0xFFD9B152.toInt()
    private const val HOLIDAY_CINNABAR_GOLD = 0xFFB4573E.toInt()
    private const val CREAM_LETTERPRESS_INK = 0xFF847D6F.toInt()
    private const val INSTAX_LETTERPRESS_INK = 0xFF8B909B.toInt()
    private const val QUARTZ_AMBER_CORE = 0xFFFFA534.toInt()
    private const val QUARTZ_AMBER_GLOW = 0x99FF4D00.toInt()
    private const val JPEG_EXPORT_QUALITY = 95

    fun renderPolaroidBitmap(
        source: Bitmap,
        style: PolaroidFrameStyle,
        showDateStamp: Boolean = true,
        timestampMillis: Long = System.currentTimeMillis(),
        customCaption: String? = null
    ): Bitmap {
        if (style == PolaroidFrameStyle.NONE) {
            return source.copy(Bitmap.Config.ARGB_8888, false)
        }

        val spec = PolaroidGeometry.computeLayout(
            photoWidth = source.width,
            photoHeight = source.height,
            style = style
        )
        val out = Bitmap.createBitmap(
            spec.canvasWidth,
            spec.canvasHeight,
            Bitmap.Config.ARGB_8888
        )
        val canvas = Canvas(out)

        // 1. Matte instant-film paper stock gradient
        val (paperTop, paperBottom) = when (style) {
            PolaroidFrameStyle.CLASSIC_CREAM -> PAPER_CREAM_TOP to PAPER_CREAM_BOTTOM
            PolaroidFrameStyle.OBSIDIAN_GOLD -> PAPER_OBSIDIAN_TOP to PAPER_OBSIDIAN_BOTTOM
            PolaroidFrameStyle.INSTAX_MINI -> PAPER_INSTAX_TOP to PAPER_INSTAX_BOTTOM
            PolaroidFrameStyle.HOLIDAY_IVORY -> PAPER_HOLIDAY_TOP to PAPER_HOLIDAY_BOTTOM
            PolaroidFrameStyle.NONE -> PAPER_CREAM_TOP to PAPER_CREAM_BOTTOM
        }
        val paperPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = LinearGradient(
                0f,
                0f,
                spec.canvasWidth * 0.35f,
                spec.canvasHeight.toFloat(),
                paperTop,
                paperBottom,
                Shader.TileMode.CLAMP
            )
        }
        val outerRect = RectF(0f, 0f, spec.canvasWidth.toFloat(), spec.canvasHeight.toFloat())
        canvas.drawRoundRect(
            outerRect,
            spec.outerCornerRadiusPx,
            spec.outerCornerRadiusPx,
            paperPaint
        )

        // 2. Draw photograph inside emulsion window
        val photoRectF = RectF(
            spec.photoLeft.toFloat(),
            spec.photoTop.toFloat(),
            spec.photoRight.toFloat(),
            spec.photoBottom.toFloat()
        )
        val saveLayer = canvas.saveLayer(photoRectF, null)
        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.BLACK }
        canvas.drawRoundRect(
            photoRectF,
            spec.innerCornerRadiusPx,
            spec.innerCornerRadiusPx,
            maskPaint
        )
        val srcPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_IN)
        }
        canvas.drawBitmap(
            source,
            Rect(0, 0, source.width, source.height),
            photoRectF,
            srcPaint
        )

        // Subtle optical instant-film edge vignette inside emulsion window
        val radius = max(spec.photoWidth, spec.photoHeight) * 0.78f
        val vigPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                photoRectF.centerX(),
                photoRectF.centerY(),
                radius,
                intArrayOf(0x00000000, 0x00000000, 0x26000000),
                floatArrayOf(0f, 0.72f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawRect(photoRectF, vigPaint)
        canvas.restoreToCount(saveLayer)

        // 3. Emulsion bezel hairline (gold trim on Obsidian, warm double trim on Holiday Ivory)
        val strokeWidth = max(1.5f, min(source.width, source.height) * 0.0028f)
        val bezelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.style = Paint.Style.STROKE
            this.strokeWidth = strokeWidth
            color = when (style) {
                PolaroidFrameStyle.OBSIDIAN_GOLD -> GOLD_FOIL_COLOR
                PolaroidFrameStyle.HOLIDAY_IVORY -> HOLIDAY_CINNABAR_GOLD
                PolaroidFrameStyle.CLASSIC_CREAM -> 0x336B6253
                PolaroidFrameStyle.INSTAX_MINI -> 0x24000000
                PolaroidFrameStyle.NONE -> Color.TRANSPARENT
            }
        }
        canvas.drawRoundRect(
            photoRectF,
            spec.innerCornerRadiusPx,
            spec.innerCornerRadiusPx,
            bezelPaint
        )
        if (style == PolaroidFrameStyle.HOLIDAY_IVORY ||
            style == PolaroidFrameStyle.OBSIDIAN_GOLD
        ) {
            val outerTrimOffset = strokeWidth * 3.2f
            val outerTrimRect = RectF(
                photoRectF.left - outerTrimOffset,
                photoRectF.top - outerTrimOffset,
                photoRectF.right + outerTrimOffset,
                photoRectF.bottom + outerTrimOffset
            )
            bezelPaint.alpha = 96
            canvas.drawRoundRect(
                outerTrimRect,
                spec.innerCornerRadiusPx + outerTrimOffset * 0.5f,
                spec.innerCornerRadiusPx + outerTrimOffset * 0.5f,
                bezelPaint
            )
        }

        // 4. Optional 1990s quartz amber film date stamp (`'26 12 24`)
        if (showDateStamp) {
            val dateText = PolaroidGeometry.formatRetroDateStamp(timestampMillis)
            val datePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = Typeface.create(Typeface.MONOSPACE, Typeface.BOLD)
                textSize = spec.dateStampTextSizePx
                textAlign = Paint.Align.RIGHT
                letterSpacing = 0.08f
                color = QUARTZ_AMBER_CORE
                setShadowLayer(
                    spec.dateStampTextSizePx * 0.28f,
                    0f,
                    0f,
                    QUARTZ_AMBER_GLOW
                )
            }
            canvas.drawText(
                dateText,
                spec.dateStampRightPx,
                spec.dateStampBaselineYPx,
                datePaint
            )
        }

        // 5. Subtle debossed film stock caption on bottom chin
        val caption = (customCaption?.takeIf { it.isNotBlank() } ?: style.filmSignature).trim()
        if (caption.isNotEmpty()) {
            val captionPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
                textSize = spec.captionTextSizePx
                textAlign = Paint.Align.CENTER
                letterSpacing = 0.22f
                color = when (style) {
                    PolaroidFrameStyle.OBSIDIAN_GOLD -> GOLD_FOIL_COLOR

                    PolaroidFrameStyle.HOLIDAY_IVORY -> HOLIDAY_CINNABAR_GOLD

                    PolaroidFrameStyle.INSTAX_MINI -> INSTAX_LETTERPRESS_INK

                    PolaroidFrameStyle.CLASSIC_CREAM,
                    PolaroidFrameStyle.NONE -> CREAM_LETTERPRESS_INK
                }
            }
            canvas.drawText(
                caption,
                spec.captionCenterXPx,
                spec.captionBaselineYPx,
                captionPaint
            )
        }

        return out
    }

    /**
     * Decodes a processed clean [ProcessedPhoto], frames it with [style], and encodes JPEG bytes.
     */
    fun renderAndEncodeJpeg(
        cleanPhoto: ProcessedPhoto,
        style: PolaroidFrameStyle,
        showDateStamp: Boolean = true,
        timestampMillis: Long = System.currentTimeMillis()
    ): ProcessedPhoto {
        if (style == PolaroidFrameStyle.NONE) return cleanPhoto
        val decoded = BitmapFactory.decodeByteArray(
            cleanPhoto.jpegBytes,
            0,
            cleanPhoto.jpegBytes.size
        ) ?: error("Failed to decode processed photo for Polaroid framing")
        var polaroidBitmap: Bitmap? = null
        try {
            polaroidBitmap = renderPolaroidBitmap(
                source = decoded,
                style = style,
                showDateStamp = showDateStamp,
                timestampMillis = timestampMillis
            )
            return encodeBitmapToProcessedPhoto(
                bitmap = polaroidBitmap,
                preservedExifTags = cleanPhoto.preservedExifTags
            )
        } finally {
            decoded.recycle()
            if (polaroidBitmap != null && polaroidBitmap !== decoded) {
                polaroidBitmap.recycle()
            }
        }
    }

    fun encodeBitmapToProcessedPhoto(
        bitmap: Bitmap,
        preservedExifTags: Map<String, String> = emptyMap()
    ): ProcessedPhoto {
        val outStream = ByteArrayOutputStream()
        check(bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_EXPORT_QUALITY, outStream)) {
            "Failed to compress Polaroid JPEG"
        }
        return ProcessedPhoto(
            jpegBytes = outStream.toByteArray(),
            width = bitmap.width,
            height = bitmap.height,
            preservedExifTags = preservedExifTags
        )
    }
}
