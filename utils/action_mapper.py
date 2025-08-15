import time
from typing import Dict

try:
    import pyautogui
except Exception:  # In headless environments, pyautogui may not import
    pyautogui = None

class GestureActionMapper:
    """
    Maps predicted gesture classes to system actions (hotkeys, media control).
    Provides cooldown to prevent repeated triggers.
    """

    def __init__(self, class_to_action: Dict[int, str], cooldown_seconds: float = 1.5):
        self.class_to_action = class_to_action
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger_time = 0.0
        self._last_action = None

    def _can_trigger(self, action: str) -> bool:
        now = time.time()
        if self._last_action != action:
            return True
        return (now - self._last_trigger_time) >= self.cooldown_seconds

    def _mark_trigger(self, action: str):
        self._last_action = action
        self._last_trigger_time = time.time()

    def trigger(self, class_index: int) -> str:
        action = self.class_to_action.get(class_index, 'none')
        if action == 'none' or pyautogui is None:
            return 'none'
        if not self._can_trigger(action):
            return 'cooldown'

        # Map actions to pyautogui calls
        try:
            if action == 'volume_up':
                pyautogui.press('volumeup')
            elif action == 'volume_down':
                pyautogui.press('volumedown')
            elif action == 'mute':
                pyautogui.press('volumemute')
            elif action == 'next_slide':
                pyautogui.press('right')
            elif action == 'prev_slide':
                pyautogui.press('left')
            elif action == 'play_pause':
                pyautogui.press('playpause')
            elif action == 'screenshot':
                pyautogui.hotkey('win', 'prtsc')
            else:
                return 'unknown'
            self._mark_trigger(action)
            return action
        except Exception:
            # If hotkeys fail (permissions or OS), ignore gracefully
            return 'error'
