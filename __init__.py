try:
    from .il_rewrite.plugin import register as _r
    _r()
except ImportError:
    pass
