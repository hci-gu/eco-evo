"""The system clipboard for the pygame viewer (section 374.8).

pygame.scrap cannot place text on the X11 clipboard with SDL 2 here, so
the text goes through SDL's own ``SDL_SetClipboardText`` in the SDL
library pygame has already loaded (the same instance: dlopen by its
soname returns the loaded handle). The viewer's window owns the
selection while it is open, as in any X11 program.
"""
import ctypes
import sys

_SONAMES = {"linux": ("libSDL2-2.0.so.0", "libSDL2.so"),
            "darwin": ("libSDL2-2.0.0.dylib", "libSDL2.dylib"),
            "win32": ("SDL2.dll",)}
_sdl = None


def _library():
    global _sdl
    if _sdl is None:
        for name in _SONAMES.get(sys.platform, _SONAMES["linux"]):
            try:
                lib = ctypes.CDLL(name)
                lib.SDL_SetClipboardText.argtypes = [ctypes.c_char_p]
                lib.SDL_SetClipboardText.restype = ctypes.c_int
                _sdl = lib
                break
            except (OSError, AttributeError):
                continue
        else:
            _sdl = False
    return _sdl or None


def copy(text):
    """Put ``text`` on the clipboard; True when it was placed."""
    lib = _library()
    if lib is not None:
        try:
            if lib.SDL_SetClipboardText(text.encode("utf-8")) == 0:
                return True
        except Exception:
            pass
    try:                                  # pygame's own module, where it works
        import pygame
        if not pygame.scrap.get_init():
            pygame.scrap.init()
        pygame.scrap.put(pygame.SCRAP_TEXT, text.encode("utf-8"))
        return True
    except Exception:
        return False
