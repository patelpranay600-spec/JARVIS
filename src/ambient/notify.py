from winotify import Notification, audio


def send_toast(title: str, message: str, app_id: str = "JARVIS") -> None:
    """Send a native Windows 10/11 toast notification."""
    toast = Notification(
        app_id=app_id,
        title=title,
        msg=message[:240],  # Keep toast body concise
        duration="short",
    )
    toast.set_audio(audio.Default, loop=False)
    toast.show()