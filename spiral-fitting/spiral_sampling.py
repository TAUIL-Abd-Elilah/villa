"""Loader for the compiled Spiral sampling helpers."""

import importlib
import os
import sys

_import_error = None


def load_spiral_sampling():
    global _import_error
    if os.environ.get('VC_DISABLE_NATIVE_SPIRAL_SAMPLING') == '1':
        return None
    try:
        return importlib.import_module('vc_spiral.spiral_sampling')
    except ImportError as error:
        _import_error = error
        return None


def spiral_sampling_unavailable_reason():
    """Explain why load_spiral_sampling() returned None, for error messages."""
    if os.environ.get('VC_DISABLE_NATIVE_SPIRAL_SAMPLING') == '1':
        return 'VC_DISABLE_NATIVE_SPIRAL_SAMPLING=1 is set'
    module = sys.modules.get('vc_spiral.spiral_sampling')
    if module is not None:
        return f'{getattr(module, "__file__", module)} is an older build'
    if _import_error is None:
        return 'vc_spiral.spiral_sampling was not imported'
    reason = f'importing it failed: {_import_error!r}'
    package = sys.modules.get('vc_spiral')
    package_dir = os.path.dirname(getattr(package, '__file__', None) or '')
    try:
        names = os.listdir(package_dir) if package_dir else []
    except OSError:
        names = []
    if package_dir and not any(
            name.startswith('spiral_sampling.') and name.endswith(('.so', '.pyd'))
            for name in names):
        reason += (
            f'. vc_spiral was imported from {package_dir}, which holds no compiled '
            'modules. The fitter puts spiral-fitting/ first on sys.path, so its '
            'source vc_spiral/ hides a non-editable install; install Spiral '
            'editable as its README does (uv sync, or pip install -e .)')
    return reason
