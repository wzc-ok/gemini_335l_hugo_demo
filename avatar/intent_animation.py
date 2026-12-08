"""Interruptible full-character animation using authored poses only."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .frame_animation import FrameAnimationPlayer
from .intent import AvatarIntent


class IntentAnimationPlayer(FrameAnimationPlayer):
    RAISE_POSES = (
        "idle", "raise_early", "raise_low", "raise_low_mid",
        "raise_mid", "raise_mid_high", "wave_center",
    )
    WAVE_POSES = ("wave_center", "wave_in", "wave_center", "wave_out")
    CELEBRATION_POSES = ("celebrate_low", "celebrate_mid", "celebrate_hold")
    EXTRA_POSES = ("celebrate_low_left", "celebrate_mid_left", "present_right", "present_left",
                   "thumbs_up_right", "thumbs_up_left", "ok_right", "ok_left",
                   "ok_both", "thumbs_up_both", "ok_right_thumbs_up_left",
                   "thumbs_up_right_ok_left", "peace_right", "peace_left",
                   "peace_both", "peace_right_ok_left", "ok_right_peace_left",
                   "peace_right_thumbs_up_left", "thumbs_up_right_peace_left")
    LEFT_POSES = tuple(f"{pose}_left" for pose in set(RAISE_POSES + WAVE_POSES) if pose != "idle")

    def __init__(self, manifest_path) -> None:
        super().__init__(manifest_path)
        missing = set(self.RAISE_POSES + self.WAVE_POSES + self.CELEBRATION_POSES + self.LEFT_POSES + self.EXTRA_POSES) - self._poses.keys()
        if missing:
            raise ValueError(f"Missing authored avatar poses: {sorted(missing)}")
        self._raise_index = 0
        self._wave_index = -1
        self._active_side = "right"
        self._last_step_s: float | None = None
        self._intent = AvatarIntent()
        self._action = "idle"
        self._greeting_start_s = float("-inf")
        self._celebration_start_s = float("-inf")
        self._celebration_exit_s = float("-inf")
        self._celebration_side = "right"
        self._preview_start_s = float("-inf")

    def set_intent(self, intent: AvatarIntent, now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        self.current_pose(now)
        if intent.present and not self._intent.present:
            self._greeting_start_s = now
        if (not intent.present or intent.right_raised or intent.left_raised or intent.both_raised
                or intent.right_presenting or intent.left_presenting
                or intent.right_thumbs_up or intent.left_thumbs_up
                or intent.right_ok or intent.left_ok
                or intent.right_peace or intent.left_peace):
            self._greeting_start_s = float("-inf")
        if intent.both_raised and not self._intent.both_raised:
            if self._intent.left_raised and not self._intent.right_raised:
                self._celebration_side = "left"
            elif self._intent.right_raised and not self._intent.left_raised:
                self._celebration_side = "right"
            else:
                self._celebration_side = self._active_side
            self._celebration_start_s = now
            self._celebration_exit_s = float("-inf")
        elif self._intent.both_raised and not intent.both_raised:
            self._celebration_exit_s = now
        self._intent = intent

    def preview(self, now_s: float | None = None) -> None:
        now = time.monotonic() if now_s is None else now_s
        self.current_pose(now)
        self._preview_start_s = now
        self._celebration_start_s = now + 1.6
        self._celebration_exit_s = float("-inf")
        self._celebration_side = "right"
        self._last_step_s = now

    def reset(self) -> None:
        self._intent = AvatarIntent()
        self._action = "idle"
        self._greeting_start_s = float("-inf")
        self._celebration_start_s = float("-inf")
        self._celebration_exit_s = float("-inf")
        self._celebration_side = "right"
        self._preview_start_s = float("-inf")
        self._raise_index = 0
        self._wave_index = -1
        self._active_side = "right"
        self._last_step_s = None

    def _dual_hand_pose(self) -> str | None:
        right = ("peace" if self._intent.right_peace else "ok" if self._intent.right_ok
                 else "thumbs_up" if self._intent.right_thumbs_up else None)
        left = ("peace" if self._intent.left_peace else "ok" if self._intent.left_ok
                else "thumbs_up" if self._intent.left_thumbs_up else None)
        if not self._intent.present or right is None or left is None:
            return None
        if right == left:
            return f"{right}_both"
        return f"{right}_right_{left}_left"

    def _desired(self, now_s: float) -> tuple[bool, bool, str, str]:
        elapsed = now_s - self._preview_start_s
        if 0 <= elapsed < 3.2:
            if 1.6 <= elapsed < 2.7:
                return True, False, "celebrating", "right"
            return elapsed < 2.7, 0.65 <= elapsed < 1.6, "preview", "right"
        if not self._intent.present:
            return False, False, "idle", self._active_side
        if self._dual_hand_pose() is not None:
            return True, False, "dual_hand", self._active_side
        if self._intent.both_raised:
            return True, False, "celebrating", self._active_side
        if self._intent.right_waving:
            return True, True, "waving", "right"
        if self._intent.left_waving:
            return True, True, "waving", "left"
        if self._intent.right_peace:
            return True, False, "peace", "right"
        if self._intent.left_peace:
            return True, False, "peace", "left"
        if self._intent.right_ok:
            return True, False, "ok", "right"
        if self._intent.left_ok:
            return True, False, "ok", "left"
        if self._intent.right_thumbs_up:
            return True, False, "thumbs_up", "right"
        if self._intent.left_thumbs_up:
            return True, False, "thumbs_up", "left"
        if self._intent.right_presenting:
            return True, False, "presenting", "right"
        if self._intent.left_presenting:
            return True, False, "presenting", "left"
        if self._intent.right_raised:
            return True, False, "holding", "right"
        if self._intent.left_raised:
            return True, False, "holding", "left"
        greeting_elapsed = now_s - self._greeting_start_s
        if 0 <= greeting_elapsed < 1.8:
            return greeting_elapsed < 1.5, 0.6 <= greeting_elapsed < 1.3, "greeting", "right"
        return False, False, "idle", self._active_side

    def _advance_once(self, raised: bool, waving: bool, special: bool = False) -> None:
        if self._wave_index >= 0:
            self._wave_index = (self._wave_index + 1) % len(self.WAVE_POSES)
            if not (raised and waving) and self.WAVE_POSES[self._wave_index] == "wave_center":
                self._wave_index = -1
            return
        if special:
            # Reuse the first two authored raise cels before the side display.
            target_index = 3
            if self._raise_index < target_index:
                self._raise_index += 1
            elif self._raise_index > target_index:
                self._raise_index -= 1
            return
        if raised and waving and self._raise_index == len(self.RAISE_POSES) - 1:
            self._wave_index = 0
        elif raised and self._raise_index < len(self.RAISE_POSES) - 1:
            self._raise_index += 1
        elif not raised and self._raise_index > 0:
            self._raise_index -= 1

    def current_pose(self, now_s: float | None = None) -> str:
        now = time.monotonic() if now_s is None else now_s
        if self._last_step_s is None or now < self._last_step_s:
            self._last_step_s = now
        raised, waving, requested_action, target_side = self._desired(now)
        if target_side != self._active_side:
            if self._raise_index == 0 and self._wave_index < 0:
                self._active_side = target_side
            elif requested_action != "celebrating":
                raised, waving = False, False
                requested_action = "lowering"
        duration = 0.12 if self._wave_index >= 0 else 0.08
        steps = 0
        while now - self._last_step_s >= duration and steps < 64:
            self._last_step_s += duration
            self._advance_once(raised, waving, requested_action in ("presenting", "thumbs_up", "ok", "peace", "dual_hand"))
            duration = 0.12 if self._wave_index >= 0 else 0.08
            steps += 1
        if steps == 64:
            self._last_step_s = now
        if requested_action in ("celebrating", "greeting", "preview", "dual_hand"):
            self._action = requested_action
        elif self._wave_index >= 0:
            self._action = "waving"
        elif requested_action in ("presenting", "thumbs_up", "ok", "peace"):
            self._action = (
                requested_action if self._raise_index == 3 else
                "raising" if self._raise_index < 3 else "lowering"
            )
        elif raised:
            self._action = "raising" if self._raise_index < len(self.RAISE_POSES) - 1 else "holding"
        else:
            self._action = "lowering" if self._raise_index > 0 else "idle"
        if requested_action == "celebrating":
            elapsed = now - self._celebration_start_s
            suffix = "_left" if self._celebration_side == "left" else ""
            if elapsed < 0.12:
                return f"celebrate_low{suffix}"
            return f"celebrate_mid{suffix}" if elapsed < 0.24 else "celebrate_hold"
        if requested_action == "dual_hand":
            return self._dual_hand_pose()
        exit_elapsed = now - self._celebration_exit_s
        if 0 <= exit_elapsed < 0.24:
            suffix = "_left" if self._celebration_side == "left" else ""
            return f"celebrate_mid{suffix}" if exit_elapsed < 0.12 else f"celebrate_low{suffix}"
        if self._wave_index >= 0:
            pose = self.WAVE_POSES[self._wave_index]
        elif requested_action == "presenting" and self._raise_index == 3:
            pose = f"present_{self._active_side}"
            return pose
        elif requested_action == "thumbs_up" and self._raise_index == 3:
            return f"thumbs_up_{self._active_side}"
        elif requested_action == "ok" and self._raise_index == 3:
            return f"ok_{self._active_side}"
        elif requested_action == "peace" and self._raise_index == 3:
            return f"peace_{self._active_side}"
        else:
            pose = self.RAISE_POSES[self._raise_index]
        return f"{pose}_left" if self._active_side == "left" and pose != "idle" else pose

    @property
    def action(self) -> str:
        return self._action

    def render(self, width: int, height: int, now_s: float | None = None) -> np.ndarray:
        key = (width, height)
        if key not in self._render_cache:
            self._render_cache[key] = {
                pose: self._compose(image, width, height)
                for pose, image in self._poses.items()
            }
        now = time.monotonic() if now_s is None else now_s
        canvas = self._render_cache[key][self.current_pose(now)].copy()
        if self._action in ("idle", "celebrating"):
            if self._action == "celebrating":
                elapsed = max(0.0, now - self._celebration_start_s)
                offset = -int(round(7 * abs(math.sin(elapsed * 7))))
            else:
                offset = int(round(2 * math.sin(now * 1.6)))
            if offset:
                matrix = np.float32([[1, 0, 0], [0, 1, offset]])
                canvas = cv2.warpAffine(canvas, matrix, (width, height), borderValue=self.BACKGROUND)
        return canvas
