package com.loctandev.tigriscam.ai

import android.graphics.Bitmap
import java.util.concurrent.AbstractExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import sun.misc.Unsafe

class OnDeviceDirectorEngineTest {

    @Test
    fun init_whenConstructed_defersProviderInitializationToWorkerExecutor() {
        val executor = RecordingExecutorService()
        val interpreterCalls = AtomicInteger(0)
        val visionCalls = AtomicInteger(0)
        val templateCalls = AtomicInteger(0)

        val engine = OnDeviceDirectorEngine(
            interpreterProvider = {
                interpreterCalls.incrementAndGet()
                throw IllegalStateException("No TFLite runtime in JVM unit test")
            },
            visionAnalyzerProvider = {
                visionCalls.incrementAndGet()
                FakeVisionPerceptionAnalyzer()
            },
            poseTemplatesProvider = {
                templateCalls.incrementAndGet()
                emptyMap()
            },
            isThermallyThrottledProvider = { false },
            executor = executor
        )

        assertEquals(0, interpreterCalls.get())
        assertEquals(0, visionCalls.get())
        assertEquals(0, templateCalls.get())
        assertEquals(1, executor.queuedTasks.size)

        executor.runAllQueued()

        assertEquals(1, templateCalls.get())
        assertEquals(1, visionCalls.get())
        assertEquals(1, interpreterCalls.get())

        engine.close()
    }

    @Test
    fun analyzeFrameAndClose_whenInterpreterProviderThrowsError_degradesGracefully() {
        val executor = RecordingExecutorService()
        val fakeVision = FakeVisionPerceptionAnalyzer()
        val stubBitmap = allocateStubBitmap()

        val engine = OnDeviceDirectorEngine(
            interpreterProvider = {
                throw UnsatisfiedLinkError("Simulated native SIGILL/JNI load failure")
            },
            visionAnalyzerProvider = { fakeVision },
            poseTemplatesProvider = { emptyMap() },
            isThermallyThrottledProvider = { false },
            executor = executor
        )

        executor.runAllQueued()

        engine.analyzeFrame(
            bitmap224 = stubBitmap,
            pitchDeg = 0f,
            rollDeg = 0f,
            zoomRatio = 1f,
            timestampMs = 1_000L
        )
        executor.runAllQueued()

        assertNull(engine.output.value)
        assertFalse(fakeVision.isClosed.get())

        engine.close()

        assertTrue(fakeVision.isClosed.get())
    }

    @Test
    fun close_whenCalledBeforeQueuedWarmupRuns_skipsNativeProviders() {
        val executor = RecordingExecutorService()
        val interpreterCalls = AtomicInteger(0)
        val visionCalls = AtomicInteger(0)

        val engine = OnDeviceDirectorEngine(
            interpreterProvider = {
                interpreterCalls.incrementAndGet()
                throw AssertionError("Should not run after close")
            },
            visionAnalyzerProvider = {
                visionCalls.incrementAndGet()
                FakeVisionPerceptionAnalyzer()
            },
            poseTemplatesProvider = { emptyMap() },
            isThermallyThrottledProvider = { false },
            executor = executor
        )

        engine.close()
        executor.runAllQueued()

        assertEquals(0, visionCalls.get())
        assertEquals(0, interpreterCalls.get())
        assertTrue(executor.isShutdown)
    }

    private class FakeVisionPerceptionAnalyzer : VisionPerceptionAnalyzer {
        val isClosed = AtomicBoolean(false)

        override fun analyze(bitmap: Bitmap): MediaPipePerception = MediaPipePerception()

        override fun close() {
            isClosed.set(true)
        }
    }

    private class RecordingExecutorService : AbstractExecutorService() {
        private var shutdown = false
        val queuedTasks = ArrayDeque<Runnable>()

        fun runAllQueued() {
            while (queuedTasks.isNotEmpty()) {
                queuedTasks.removeFirst().run()
            }
        }

        override fun shutdown() {
            shutdown = true
        }

        override fun shutdownNow(): MutableList<Runnable> {
            shutdown = true
            val remaining = queuedTasks.toMutableList()
            queuedTasks.clear()
            return remaining
        }

        override fun isShutdown(): Boolean = shutdown

        override fun isTerminated(): Boolean = shutdown && queuedTasks.isEmpty()

        override fun awaitTermination(timeout: Long, unit: TimeUnit): Boolean = true

        override fun execute(command: Runnable) {
            if (!shutdown) {
                queuedTasks.addLast(command)
            }
        }
    }

    private companion object {
        fun allocateStubBitmap(): Bitmap {
            val unsafeField = Unsafe::class.java.getDeclaredField("theUnsafe")
            unsafeField.isAccessible = true
            val unsafe = unsafeField.get(null) as Unsafe
            return unsafe.allocateInstance(Bitmap::class.java) as Bitmap
        }
    }
}
