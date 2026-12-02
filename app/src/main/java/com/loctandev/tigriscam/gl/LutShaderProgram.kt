package com.loctandev.tigriscam.gl

import android.opengl.GLES11Ext
import android.opengl.GLES30
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * OpenGL ES 3.0 shader program implementing the shared 5-step film-grade 3D-LUT pipeline.
 *
 * Uses identical GLSL 3.00 es math for both live OES preview (`samplerExternalOES`) and
 * offscreen full-resolution photo capture (`sampler2D`).
 *
 * Once constructed on the GL thread, [draw] performs zero heap allocations per frame.
 */
class LutShaderProgram(private val useExternalOes: Boolean) {
    private val programId: Int
    private val inputTextureTarget: Int = if (useExternalOes) {
        GLES11Ext.GL_TEXTURE_EXTERNAL_OES
    } else {
        GLES30.GL_TEXTURE_2D
    }

    private val mvpMatrixLocation: Int
    private val texMatrixLocation: Int
    private val inputTexLocation: Int
    private val lutTexLocation: Int
    private val hasLutLocation: Int
    private val lutIntensityLocation: Int
    private val skinProtectLocation: Int
    private val halationLocation: Int
    private val grainLocation: Int
    private val vignetteLocation: Int
    private val timeLocation: Int
    private val aspectRatioLocation: Int

    private val positionBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(QUAD_POSITIONS.size * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .apply {
            put(QUAD_POSITIONS)
            position(0)
        }

    private val texCoordBuffer: FloatBuffer = ByteBuffer
        .allocateDirect(QUAD_TEX_COORDS.size * Float.SIZE_BYTES)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .apply {
            put(QUAD_TEX_COORDS)
            position(0)
        }

    private var released = false

    init {
        val vertexShader = compileShader(GLES30.GL_VERTEX_SHADER, VERTEX_SHADER_SOURCE)
        val fragmentShader = try {
            compileShader(GLES30.GL_FRAGMENT_SHADER, buildFragmentShader(useExternalOes))
        } catch (error: Throwable) {
            GLES30.glDeleteShader(vertexShader)
            throw error
        }

        programId = linkProgram(vertexShader, fragmentShader)
        GLES30.glDeleteShader(vertexShader)
        GLES30.glDeleteShader(fragmentShader)

        mvpMatrixLocation = GLES30.glGetUniformLocation(programId, "uMvpMatrix")
        texMatrixLocation = GLES30.glGetUniformLocation(programId, "uTexMatrix")
        inputTexLocation = GLES30.glGetUniformLocation(programId, "uInputTex")
        lutTexLocation = GLES30.glGetUniformLocation(programId, "uLutTex")
        hasLutLocation = GLES30.glGetUniformLocation(programId, "uHasLut")
        lutIntensityLocation = GLES30.glGetUniformLocation(programId, "uLutIntensity")
        skinProtectLocation = GLES30.glGetUniformLocation(programId, "uSkinProtect")
        halationLocation = GLES30.glGetUniformLocation(programId, "uHalation")
        grainLocation = GLES30.glGetUniformLocation(programId, "uGrain")
        vignetteLocation = GLES30.glGetUniformLocation(programId, "uVignette")
        timeLocation = GLES30.glGetUniformLocation(programId, "uTime")
        aspectRatioLocation = GLES30.glGetUniformLocation(programId, "uAspectRatio")
    }

    /**
     * Draws a full-screen quad applying the 5-step film-grade LUT shader.
     * Performs zero heap allocations.
     */
    fun draw(
        inputTextureId: Int,
        lutTextureId: Int,
        hasLut: Boolean,
        params: LutRenderParams,
        mvpMatrix: FloatArray,
        texMatrix: FloatArray,
        timeSeconds: Float,
        aspectRatio: Float
    ) {
        if (released) return

        GLES30.glUseProgram(programId)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(inputTextureTarget, inputTextureId)
        GLES30.glUniform1i(inputTexLocation, 0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, lutTextureId)
        GLES30.glUniform1i(lutTexLocation, 1)

        GLES30.glUniformMatrix4fv(mvpMatrixLocation, 1, false, mvpMatrix, 0)
        GLES30.glUniformMatrix4fv(texMatrixLocation, 1, false, texMatrix, 0)
        GLES30.glUniform1i(hasLutLocation, if (hasLut) 1 else 0)
        GLES30.glUniform1f(lutIntensityLocation, params.lutIntensity)
        GLES30.glUniform1f(skinProtectLocation, params.skinProtect)
        GLES30.glUniform1f(halationLocation, params.halation)
        GLES30.glUniform1f(grainLocation, params.grain)
        GLES30.glUniform1f(vignetteLocation, params.vignette)
        GLES30.glUniform1f(timeLocation, timeSeconds)
        GLES30.glUniform1f(aspectRatioLocation, if (aspectRatio > 0f) aspectRatio else 1.0f)

        positionBuffer.position(0)
        GLES30.glEnableVertexAttribArray(POSITION_ATTRIB_LOCATION)
        GLES30.glVertexAttribPointer(
            POSITION_ATTRIB_LOCATION,
            2,
            GLES30.GL_FLOAT,
            false,
            0,
            positionBuffer
        )

        texCoordBuffer.position(0)
        GLES30.glEnableVertexAttribArray(TEX_COORD_ATTRIB_LOCATION)
        GLES30.glVertexAttribPointer(
            TEX_COORD_ATTRIB_LOCATION,
            2,
            GLES30.GL_FLOAT,
            false,
            0,
            texCoordBuffer
        )

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

        GLES30.glDisableVertexAttribArray(POSITION_ATTRIB_LOCATION)
        GLES30.glDisableVertexAttribArray(TEX_COORD_ATTRIB_LOCATION)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_3D, 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(inputTextureTarget, 0)
        GLES30.glUseProgram(0)
    }

    /**
     * Releases the compiled GL program. Must be called on the GL thread.
     */
    fun release() {
        if (released) return
        released = true
        GLES30.glDeleteProgram(programId)
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES30.glCreateShader(type)
        check(shader != 0) { "glCreateShader failed for type=$type" }
        GLES30.glShaderSource(shader, source)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetShaderInfoLog(shader)
            GLES30.glDeleteShader(shader)
            error("GLSL compile error (type=$type): $log")
        }
        return shader
    }

    private fun linkProgram(vertexShader: Int, fragmentShader: Int): Int {
        val program = GLES30.glCreateProgram()
        check(program != 0) { "glCreateProgram failed" }
        GLES30.glAttachShader(program, vertexShader)
        GLES30.glAttachShader(program, fragmentShader)
        GLES30.glLinkProgram(program)
        val status = IntArray(1)
        GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            val log = GLES30.glGetProgramInfoLog(program)
            GLES30.glDeleteProgram(program)
            error("GLSL link error: $log")
        }
        return program
    }

    companion object {
        private const val POSITION_ATTRIB_LOCATION = 0
        private const val TEX_COORD_ATTRIB_LOCATION = 1

        private val QUAD_POSITIONS = floatArrayOf(
            -1.0f,
            -1.0f,
            1.0f,
            -1.0f,
            -1.0f,
            1.0f,
            1.0f,
            1.0f
        )

        private val QUAD_TEX_COORDS = floatArrayOf(
            0.0f,
            0.0f,
            1.0f,
            0.0f,
            0.0f,
            1.0f,
            1.0f,
            1.0f
        )

        const val VERTEX_SHADER_SOURCE = """#version 300 es
layout(location = 0) in vec2 aPosition;
layout(location = 1) in vec2 aTexCoord;

uniform mat4 uMvpMatrix;
uniform mat4 uTexMatrix;

out vec2 vInputTexCoord;
out vec2 vScreenCoord;

void main() {
    gl_Position = uMvpMatrix * vec4(aPosition, 0.0, 1.0);
    vScreenCoord = aTexCoord;
    vInputTexCoord = (uTexMatrix * vec4(aTexCoord, 0.0, 1.0)).xy;
}
"""

        /**
         * Builds the shared GLSL 3.00 es fragment shader for either OES preview or 2D capture.
         */
        fun buildFragmentShader(useExternalOes: Boolean): String {
            val extensionHeader = if (useExternalOes) {
                "#extension GL_OES_EGL_image_external_essl3 : require\n"
            } else {
                ""
            }
            val inputSamplerType = if (useExternalOes) "samplerExternalOES" else "sampler2D"

            return """#version 300 es
$extensionHeader
precision highp float;
precision highp sampler3D;

in vec2 vInputTexCoord;
in vec2 vScreenCoord;

uniform $inputSamplerType uInputTex;
uniform highp sampler3D uLutTex;
uniform mat4 uTexMatrix;
uniform int uHasLut;
uniform float uLutIntensity;
uniform float uSkinProtect;
uniform float uHalation;
uniform float uGrain;
uniform float uVignette;
uniform float uTime;
uniform float uAspectRatio;

out vec4 fragColor;

// Sin-free 2D hash to prevent precision striping on mobile GPUs.
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float sampleHighlightGlow(vec2 screenOffset) {
    vec2 texOffset = (uTexMatrix * vec4(screenOffset, 0.0, 0.0)).xy;
    vec3 s = clamp(texture(uInputTex, vInputTexCoord + texOffset).rgb, 0.0, 1.0);
    float lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
    return smoothstep(0.76, 0.98, lum);
}

void main() {
    vec3 baseColor = clamp(texture(uInputTex, vInputTexCoord).rgb, 0.0, 1.0);

    // Step 1: 3D-LUT trilinear lookup with half-texel correction blended by uLutIntensity.
    vec3 graded = baseColor;
    if (uHasLut > 0) {
        vec3 lutCoord = (baseColor * 63.0 + 0.5) / 64.0;
        vec3 lutSample = texture(uLutTex, lutCoord).rgb;
        graded = mix(baseColor, lutSample, clamp(uLutIntensity, 0.0, 1.0));
    }

    // Step 2: YCbCr skin-tone protection mask scaled by uSkinProtect.
    if (uHasLut > 0 && uSkinProtect > 0.001) {
        float y = dot(baseColor, vec3(0.299, 0.587, 0.114));
        float cb = -0.168736 * baseColor.r - 0.331264 * baseColor.g + 0.500000 * baseColor.b + 0.5;
        float cr =  0.500000 * baseColor.r - 0.418688 * baseColor.g - 0.081312 * baseColor.b + 0.5;
        float cbDist = (cb - 0.415) / 0.095;
        float crDist = (cr - 0.595) / 0.080;
        float chromaMask = exp(-0.5 * (cbDist * cbDist + crDist * crDist));
        float lumaMask = smoothstep(0.08, 0.20, y) * (1.0 - smoothstep(0.88, 0.98, y));
        float skinMask = clamp(chromaMask * lumaMask, 0.0, 1.0) * clamp(uSkinProtect, 0.0, 1.0);
        graded = mix(graded, baseColor, skinMask * 0.70);
    }

    // Step 3: Highlight-threshold warm halation scaled by uHalation.
    float safeAspect = max(uAspectRatio, 0.25);
    if (uHalation > 0.001) {
        vec2 rInner = vec2(0.0032 / safeAspect, 0.0032);
        vec2 rOuter = vec2(0.0072 / safeAspect, 0.0072);
        float glow = 0.0;
        glow += sampleHighlightGlow(vec2( rInner.x,  0.0)) * 0.11;
        glow += sampleHighlightGlow(vec2(-rInner.x,  0.0)) * 0.11;
        glow += sampleHighlightGlow(vec2( 0.0,  rInner.y)) * 0.11;
        glow += sampleHighlightGlow(vec2( 0.0, -rInner.y)) * 0.11;

        glow += sampleHighlightGlow(vec2( rOuter.x,  0.0)) * 0.07;
        glow += sampleHighlightGlow(vec2(-rOuter.x,  0.0)) * 0.07;
        glow += sampleHighlightGlow(vec2( 0.0,  rOuter.y)) * 0.07;
        glow += sampleHighlightGlow(vec2( 0.0, -rOuter.y)) * 0.07;

        vec2 rDiag = rOuter * 0.7071;
        glow += sampleHighlightGlow(vec2( rDiag.x,  rDiag.y)) * 0.07;
        glow += sampleHighlightGlow(vec2(-rDiag.x,  rDiag.y)) * 0.07;
        glow += sampleHighlightGlow(vec2( rDiag.x, -rDiag.y)) * 0.07;
        glow += sampleHighlightGlow(vec2(-rDiag.x, -rDiag.y)) * 0.07;

        vec3 halationTint = vec3(1.0, 0.38, 0.12);
        graded += halationTint * glow * clamp(uHalation, 0.0, 1.0) * 0.65;
    }

    // Step 4: Luminance-weighted film grain with uTime seed scaled by uGrain.
    if (uGrain > 0.001) {
        float luma = dot(clamp(graded, 0.0, 1.0), vec3(0.299, 0.587, 0.114));
        float lumaWeight = 1.0 - smoothstep(0.55, 1.0, luma) * 0.65;
        vec2 grainCoord = floor(vScreenCoord * vec2(1080.0 * safeAspect, 1080.0));
        float n1 = hash12(grainCoord + fract(uTime) * 137.0);
        float n2 = hash12(grainCoord * 0.5 + fract(uTime * 1.31) * 293.0);
        float grainNoise = (n1 + n2) - 1.0;
        graded += grainNoise * (0.085 * clamp(uGrain, 0.0, 1.0) * lumaWeight);
    }

    // Step 5: Optical vignette + soft highlight roll-off scaled by uVignette.
    if (uVignette > 0.001) {
        vec2 centered = vScreenCoord - vec2(0.5);
        centered.x *= safeAspect;
        float maxRadius = max(0.5 * sqrt(safeAspect * safeAspect + 1.0), 0.7071);
        float dist = length(centered) / maxRadius;
        float vigCurve = smoothstep(0.35, 1.05, dist);
        float vigFactor = 1.0 - vigCurve * clamp(uVignette, 0.0, 1.0) * 0.55;
        graded *= vigFactor;
    }

    vec3 shoulder = 1.0 - exp(-(max(graded - 0.82, 0.0)) * 5.5555) * 0.18;
    graded = mix(graded, min(graded, shoulder), step(vec3(0.82), graded));

    fragColor = vec4(clamp(graded, 0.0, 1.0), 1.0);
}
"""
        }
    }
}
