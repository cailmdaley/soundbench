"""Playable physical instruments, audio measurement and recording fits."""
__all__ = ["Note", "render", "presets", "notes_to_midi", "report", "ab", "instruments", "audition"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    if name in ("report", "ab"):
        from . import qa
        return getattr(qa, name)
    if name in ("instruments", "audition"):
        from . import catalog
        return getattr(catalog, name)
    from . import api
    return getattr(api, name)
