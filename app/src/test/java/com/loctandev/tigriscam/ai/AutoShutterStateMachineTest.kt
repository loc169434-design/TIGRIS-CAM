package com.loctandev.tigriscam.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AutoShutterStateMachineTest {
    @Test
    fun update_poseAndEyesOpenHeld600ms_triggersCountdown321AndFire() {
        val machine = AutoShutterStateMachine()
        machine.mode = AutoShutterMode.POSE_OR_PALM

        val start = machine.update(
            0L,
            poseMatchScore = 0.92f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.HOLDING, start.step)
        assertEquals(0f, start.holdProgress, 1e-4f)

        val mid = machine.update(
            300L,
            poseMatchScore = 0.90f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.HOLDING, mid.step)
        assertEquals(0.5f, mid.holdProgress, 1e-4f)

        val c3 = machine.update(
            600L,
            poseMatchScore = 0.91f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.COUNTDOWN_3, c3.step)
        assertEquals(3, c3.countdownNumber)
        assertEquals(AutoShutterTriggerReason.POSE_MATCH, c3.triggerReason)

        val c2 = machine.update(
            1600L,
            poseMatchScore = 0.91f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.COUNTDOWN_2, c2.step)
        assertEquals(2, c2.countdownNumber)

        val c1 = machine.update(
            2600L,
            poseMatchScore = 0.91f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.COUNTDOWN_1, c1.step)
        assertEquals(1, c1.countdownNumber)

        val fire = machine.update(
            3600L,
            poseMatchScore = 0.91f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.FIRE, fire.step)
        assertTrue(fire.isTriggerFired)
        assertNull(fire.countdownNumber)
    }

    @Test
    fun update_eyesClosedDuringPoseHold_blocksTriggerAndResetsHold() {
        val machine = AutoShutterStateMachine()
        machine.mode = AutoShutterMode.POSE_OR_PALM

        val holding = machine.update(
            0L,
            poseMatchScore = 0.95f,
            motionDelta = 0.001f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.HOLDING, holding.step)

        val blocked = machine.update(
            700L,
            poseMatchScore = 0.95f,
            motionDelta = 0.001f,
            allEyesOpen = false,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.IDLE, blocked.step)
        assertFalse(blocked.isTriggerFired)

        // Re-opening eyes restarts the 600ms hold timer from scratch
        val restarted = machine.update(
            800L,
            poseMatchScore = 0.95f,
            motionDelta = 0.001f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.HOLDING, restarted.step)
        assertEquals(0f, restarted.holdProgress, 1e-4f)
    }

    @Test
    fun update_excessiveMotionDuringPoseHold_blocksTrigger() {
        val machine = AutoShutterStateMachine()
        machine.mode = AutoShutterMode.POSE_OR_PALM

        machine.update(
            0L,
            poseMatchScore = 0.93f,
            motionDelta = 0.005f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        val shaken = machine.update(
            650L,
            poseMatchScore = 0.93f,
            motionDelta = 0.08f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )

        assertEquals(AutoShutterStep.IDLE, shaken.step)
        assertFalse(shaken.isTriggerFired)
    }

    @Test
    fun update_openPalmHeld400ms_triggersCountdownEvenAfterPalmLowered() {
        val machine = AutoShutterStateMachine()
        machine.mode = AutoShutterMode.POSE_OR_PALM

        val holdStart = machine.update(
            100L,
            poseMatchScore = 0.2f,
            motionDelta = 0.1f,
            allEyesOpen = true,
            isOpenPalmDetected = true
        )
        assertEquals(AutoShutterStep.HOLDING, holdStart.step)
        assertEquals(AutoShutterTriggerReason.OPEN_PALM, holdStart.triggerReason)

        val c3 = machine.update(
            500L,
            poseMatchScore = 0.2f,
            motionDelta = 0.1f,
            allEyesOpen = true,
            isOpenPalmDetected = true
        )
        assertEquals(AutoShutterStep.COUNTDOWN_3, c3.step)
        assertEquals(3, c3.countdownNumber)
        assertEquals(AutoShutterTriggerReason.OPEN_PALM, c3.triggerReason)

        // User lowers palm during countdown -> countdown must continue to FIRE
        val c2 = machine.update(
            1500L,
            poseMatchScore = 0.2f,
            motionDelta = 0.1f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.COUNTDOWN_2, c2.step)

        val c1 = machine.update(
            2500L,
            poseMatchScore = 0.2f,
            motionDelta = 0.1f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.COUNTDOWN_1, c1.step)

        val fire = machine.update(
            3500L,
            poseMatchScore = 0.2f,
            motionDelta = 0.1f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.FIRE, fire.step)
        assertTrue(fire.isTriggerFired)
    }

    @Test
    fun update_afterFire_enforces2500msCooldownBeforeRetrigger() {
        val machine = AutoShutterStateMachine()
        machine.mode = AutoShutterMode.POSE_OR_PALM

        // Trigger Open_Palm at t=0 -> t=400 -> FIRE at t=3400
        machine.update(0L, 0f, 0f, allEyesOpen = true, isOpenPalmDetected = true)
        machine.update(400L, 0f, 0f, allEyesOpen = true, isOpenPalmDetected = true)
        val fire = machine.update(3400L, 0f, 0f, allEyesOpen = true, isOpenPalmDetected = true)
        assertEquals(AutoShutterStep.FIRE, fire.step)

        // Immediately enters 2500ms cooldown (until t=5900)
        val cooldownMid = machine.update(
            4400L,
            0.95f,
            0f,
            allEyesOpen = true,
            isOpenPalmDetected = true
        )
        assertEquals(AutoShutterStep.COOLDOWN, cooldownMid.step)
        assertEquals(1500L, cooldownMid.remainingCooldownMs)
        assertFalse(cooldownMid.isTriggerFired)

        val cooldownEndEdge = machine.update(
            5899L,
            0.95f,
            0f,
            allEyesOpen = true,
            isOpenPalmDetected = true
        )
        assertEquals(AutoShutterStep.COOLDOWN, cooldownEndEdge.step)
        assertEquals(1L, cooldownEndEdge.remainingCooldownMs)

        // At t=5900 cooldown expires and allows new hold
        val readyAgain = machine.update(
            5900L,
            0.95f,
            0f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )
        assertEquals(AutoShutterStep.HOLDING, readyAgain.step)
        assertEquals(0L, readyAgain.remainingCooldownMs)
    }

    @Test
    fun update_modeOff_resetsStateToIdle() {
        val machine = AutoShutterStateMachine()
        machine.mode = AutoShutterMode.POSE_OR_PALM
        machine.update(
            0L,
            poseMatchScore = 0.95f,
            motionDelta = 0f,
            allEyesOpen = true,
            isOpenPalmDetected = false
        )

        machine.mode = AutoShutterMode.OFF
        val status = machine.update(
            700L,
            poseMatchScore = 0.95f,
            motionDelta = 0f,
            allEyesOpen = true,
            isOpenPalmDetected = true
        )

        assertEquals(AutoShutterMode.OFF, status.mode)
        assertEquals(AutoShutterStep.IDLE, status.step)
        assertFalse(status.isTriggerFired)
    }
}
