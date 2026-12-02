package com.loctandev.tigriscam.data.filter

import java.io.File
import java.io.InputStream
import java.security.MessageDigest

/**
 * Computes and verifies lowercase hexadecimal SHA-256 digests for `.tigrpack` LUT integrity.
 */
object Sha256Verifier {
    const val ALGORITHM_SHA_256 = "SHA-256"
    const val HEX_HASH_LENGTH = 64
    private const val STREAM_BUFFER_BYTES = 8192
    private val HEX_DIGITS_REGEX = Regex("^[a-fA-F0-9]{$HEX_HASH_LENGTH}$")

    /** Returns the lowercase 64-char SHA-256 hex digest of [bytes]. */
    fun computeHex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance(ALGORITHM_SHA_256).digest(bytes)
        return digest.toLowerHexString()
    }

    /** Streams [inputStream] without buffering everything in memory and returns its SHA-256 hex digest. */
    fun computeHex(inputStream: InputStream): String {
        val digest = MessageDigest.getInstance(ALGORITHM_SHA_256)
        val buffer = ByteArray(STREAM_BUFFER_BYTES)
        while (true) {
            val bytesRead = inputStream.read(buffer)
            if (bytesRead <= 0) break
            digest.update(buffer, 0, bytesRead)
        }
        return digest.digest().toLowerHexString()
    }

    /** Returns true iff [expectedHex] is a valid 64-char hex digest matching [bytes]. */
    fun verify(bytes: ByteArray, expectedHex: String): Boolean {
        if (!isValidHexDigest(expectedHex)) return false
        return computeHex(bytes).equals(expectedHex, ignoreCase = true)
    }

    /** Returns true iff [expectedHex] matches the SHA-256 digest read from [inputStream]. */
    fun verify(inputStream: InputStream, expectedHex: String): Boolean {
        if (!isValidHexDigest(expectedHex)) return false
        return computeHex(inputStream).equals(expectedHex, ignoreCase = true)
    }

    /** Returns true iff [file] exists and matches [expectedHex]. */
    fun verifyFile(file: File, expectedHex: String): Boolean {
        if (!file.isFile || !isValidHexDigest(expectedHex)) return false
        return file.inputStream().use { stream -> verify(stream, expectedHex) }
    }

    /** Returns true when [hex] is a 64-character hexadecimal string. */
    fun isValidHexDigest(hex: String): Boolean = HEX_DIGITS_REGEX.matches(hex)

    private fun ByteArray.toLowerHexString(): String = joinToString(separator = "") { byte ->
        "%02x".format(byte.toInt() and 0xFF)
    }
}
