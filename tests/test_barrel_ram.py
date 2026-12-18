import pytest

from main.barrel_ram import SLOTS, attack_height, read_tracks


def test_ram_phases_and_coordinates():
    ram = bytearray(65536)
    for slot, phase in zip(SLOTS, [0, 2, 8, 12]):
        ram[slot + 2] = phase
        ram[slot + 6:slot + 8] = (265).to_bytes(2, 'little')
        ram[slot + 10] = 192
    assert read_tracks(ram) == [
        dict(id=SLOTS[2], x=137, y=168),
        dict(id=SLOTS[3], x=137, y=168),
    ]
    with pytest.raises(ValueError):
        read_tracks(ram[:1024])


def test_dense_wave_threshold():
    ram = bytearray(65536)
    for counter, height in [(13, 70), (12, 55), (0, 55), (255, 70)]:
        ram[0x9750] = counter
        assert attack_height(ram) == height
