package com.loctandev.tigriscam.gl

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LutShaderProgramTest {

    @Test
    fun buildFragmentShader_externalOes_includesExtensionAndExternalSampler() {
        val shader = LutShaderProgram.buildFragmentShader(useExternalOes = true)
        assertTrue(shader.contains("#version 300 es"))
        assertTrue(shader.contains("#extension GL_OES_EGL_image_external_essl3 : require"))
        assertTrue(shader.contains("uniform samplerExternalOES uInputTex;"))
        assertTrue(shader.contains("(baseColor * 63.0 + 0.5) / 64.0"))
    }

    @Test
    fun buildFragmentShader_sampler2d_omitsExtensionAndUsesSampler2D() {
        val shader = LutShaderProgram.buildFragmentShader(useExternalOes = false)
        assertTrue(shader.contains("#version 300 es"))
        assertFalse(shader.contains("GL_OES_EGL_image_external_essl3"))
        assertTrue(shader.contains("uniform sampler2D uInputTex;"))
    }

    @Test
    fun buildFragmentShader_sharedPipeline_keepsIdenticalFiveStepBody() {
        val oesBody = LutShaderProgram.buildFragmentShader(useExternalOes = true)
            .replace("#extension GL_OES_EGL_image_external_essl3 : require\n", "")
            .replace("uniform samplerExternalOES uInputTex;", "uniform sampler2D uInputTex;")

        val captureBody = LutShaderProgram.buildFragmentShader(useExternalOes = false)
        assertEquals(captureBody, oesBody)
    }
}
