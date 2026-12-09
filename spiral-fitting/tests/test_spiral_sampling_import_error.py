"""A missing vc_spiral.spiral_sampling says why it is missing.

fit_spiral.py puts spiral-fitting/ first on sys.path, and spiral-fitting/vc_spiral/
holds only __init__.py, so it hides a non-editable install of the compiled
package. The patch sampler is built only after the inputs are read; its error
must name the cause instead of only asking for a rebuild.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

SPIRAL_DIR = Path(__file__).resolve().parents[1]


def _run(code, tmp_path, env_extra=None):
    shadow = tmp_path / 'vc_spiral'
    shadow.mkdir()
    (shadow / '__init__.py').write_text('"""source folder without compiled modules"""\n')
    env = {key: value for key, value in os.environ.items()
           if key != 'VC_DISABLE_NATIVE_SPIRAL_SAMPLING'}
    env.update(env_extra or {})
    prelude = (
        'import sys\n'
        f'sys.path[:0] = [{str(tmp_path)!r}, {str(SPIRAL_DIR)!r}]\n')
    return subprocess.run(
        [sys.executable, '-c', prelude + textwrap.dedent(code)],
        env=env, capture_output=True, text=True, timeout=600)


def test_reason_names_a_shadowing_source_folder(tmp_path):
    result = _run('''
        from spiral_sampling import load_spiral_sampling, spiral_sampling_unavailable_reason
        assert load_spiral_sampling() is None
        print(spiral_sampling_unavailable_reason())
    ''', tmp_path)
    assert result.returncode == 0, result.stderr
    assert 'ModuleNotFoundError' in result.stdout
    assert str(tmp_path / 'vc_spiral') in result.stdout
    assert 'holds no compiled modules' in result.stdout
    assert 'pip install -e .' in result.stdout


def test_reason_names_the_disable_switch(tmp_path):
    result = _run('''
        from spiral_sampling import load_spiral_sampling, spiral_sampling_unavailable_reason
        assert load_spiral_sampling() is None
        print(spiral_sampling_unavailable_reason())
    ''', tmp_path, {'VC_DISABLE_NATIVE_SPIRAL_SAMPLING': '1'})
    assert result.returncode == 0, result.stderr
    assert 'VC_DISABLE_NATIVE_SPIRAL_SAMPLING=1' in result.stdout


def test_patch_sampler_error_carries_the_reason(tmp_path):
    result = _run('''
        import numpy as np
        import fit_spiral
        try:
            fit_spiral._make_patch_sampling_atlas([np.ones((4, 4), dtype=bool)])
        except RuntimeError as error:
            print(error)
    ''', tmp_path)
    assert result.returncode == 0, result.stderr
    assert 'requires vc_spiral.spiral_sampling.PatchSamplingAtlas' in result.stdout
    assert 'holds no compiled modules' in result.stdout
