import pytest

from robodojo_runtime.camera_readiness import restore_missing_full_aperture


class Settings:
    def __init__(self, values):
        self.values = list(values)
        self.writes = []

    def get(self, path):
        return self.values[int(path.rsplit('/', 1)[1])]

    def set(self, path, value):
        self.writes.append((path, value))
        self.values = list(value)


def test_missing_window_restores_only_verified_full_aperture():
    settings = Settings([None] * 4)
    assert restore_missing_full_aperture(settings, [(0, 0, 1, 1)] * 4, target_present=True)
    assert settings.values == [0, 0, 1, 1]
    assert settings.writes == [('/rtx/dataWindowNDC', [0, 0, 1, 1])]


def test_existing_non_default_window_is_never_modified():
    settings = Settings([-0.1, -0.1, 1.1, 1.1])
    assert not restore_missing_full_aperture(settings, [(0, 0, 1, 1)], target_present=True)
    assert settings.writes == []


@pytest.mark.parametrize('values,windows,target', [
    ([None, 0, 1, 1], [(0, 0, 1, 1)], True),
    ([None] * 4, [(0, 0, 1, 1), (-.1, -.1, 1.1, 1.1)], True),
    ([None] * 4, [(0, 0, 1, 1)], False),
    ([None] * 4, [], True),
])
def test_unsafe_or_unknown_window_fails_without_writing(values, windows, target):
    settings = Settings(values)
    with pytest.raises(RuntimeError):
        restore_missing_full_aperture(settings, windows, target_present=target)
    assert settings.writes == []


def test_setting_write_must_take_effect():
    class Broken(Settings):
        def set(self, path, value):
            self.writes.append((path, value))
    with pytest.raises(RuntimeError, match='Failed to restore'):
        restore_missing_full_aperture(Broken([None] * 4), [(0, 0, 1, 1)], target_present=True)
