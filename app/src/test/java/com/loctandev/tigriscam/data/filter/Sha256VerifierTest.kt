package com.loctandev.tigriscam.data.filter

import java.io.ByteArrayInputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class Sha256VerifierTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun computeHex_knownPayload_matchesStandardSha256() {
        val digest = Sha256Verifier.computeHex("tigriscam".toByteArray(Charsets.UTF_8))
        val expected = "6f3ebd0a3011ac93d3c6f1ca9aaff0709e770012fd66541dac9b00c191e1ae8c"
        assertEquals(expected, digest)
        assertEquals(64, digest.length)
    }

    @Test
    fun verify_validDigestCaseInsensitive_returnsTrue() {
        val payload = "hald8_lut_payload".toByteArray(Charsets.UTF_8)
        val hex = Sha256Verifier.computeHex(payload)
        assertTrue(Sha256Verifier.verify(payload, hex))
        assertTrue(Sha256Verifier.verify(payload, hex.uppercase()))
        assertTrue(Sha256Verifier.verify(ByteArrayInputStream(payload), hex))
    }

    @Test
    fun verify_corruptedPayload_returnsFalse() {
        val original = "hald8_lut_payload".toByteArray(Charsets.UTF_8)
        val expectedHex = Sha256Verifier.computeHex(original)
        val tampered = original.copyOf().also { it[0] = (it[0].toInt() xor 0xFF).toByte() }

        assertFalse(Sha256Verifier.verify(tampered, expectedHex))
        assertFalse(Sha256Verifier.verify(ByteArrayInputStream(tampered), expectedHex))
    }

    @Test
    fun verify_malformedHexDigest_returnsFalse() {
        val payload = "abc".toByteArray(Charsets.UTF_8)
        assertFalse(Sha256Verifier.verify(payload, "not-a-sha256"))
        assertFalse(Sha256Verifier.verify(payload, ""))
    }

    @Test
    fun verifyFile_validAndTamperedFiles_returnsExpectedResult() {
        val file = tempFolder.newFile("lut_hald8.png")
        val content = byteArrayOf(1, 2, 3, 4, 5, 6)
        file.writeBytes(content)
        val expectedHex = Sha256Verifier.computeHex(content)

        assertTrue(Sha256Verifier.verifyFile(file, expectedHex))

        file.writeBytes(byteArrayOf(1, 2, 3, 4, 5, 7))
        assertFalse(Sha256Verifier.verifyFile(file, expectedHex))
    }
}
