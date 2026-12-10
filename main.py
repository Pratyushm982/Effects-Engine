"""Effects Engine (E²) launcher.

    .\\.venv\\Scripts\\python main.py [image]                 # open the desktop app
    .\\.venv\\Scripts\\python main.py [image] --smoke-test    # offscreen self-check
"""
import sys


def _attach_console() -> None:
    """The frozen exe is a windowed app with no console. For --smoke-test,
    print to the console it was started from (if any)."""
    if not getattr(sys, "frozen", False) or sys.stdout is not None:
        return
    import ctypes
    if ctypes.windll.kernel32.AttachConsole(-1):        # ATTACH_PARENT_PROCESS
        sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
        sys.stderr = sys.stdout


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    smoke = "--smoke-test" in argv
    args = [a for a in argv if not a.startswith("--")]
    image = args[0] if args else None
    if smoke:
        _attach_console()
        from ui.app import smoke_test
        return smoke_test(image)
    from ui.app import run
    return run(image)


if __name__ == "__main__":
    sys.exit(main())
