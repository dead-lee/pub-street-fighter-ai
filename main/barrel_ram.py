"""美版 Genesis，stable-retro 1.0.x 的原始 RAM 字节序。只读，不改游戏。"""

SLOTS = range(0x88D0, 0x8A10, 0x50)
PERFECT = 0x9743


def read_tracks(ram):
    """四个对象槽循环使用。0 空闲，2 滑槽内，4 至 12 为场内阶段。"""
    if len(ram) != 65536:
        raise ValueError("Expected 64 KiB Genesis RAM")
    tracks = []
    for slot in SLOTS:
        if ram[slot + 2] not in (4, 6, 8, 10, 12):
            continue
        x = int.from_bytes(ram[slot+6:slot+8], "little")
        y = int.from_bytes(ram[slot+10:slot+12], "little")
        tracks.append(dict(id=slot, x=x-128, y=y-24))
    return tracks


def attack_height(ram):
    """密集波次前提早接桶。计数器发完最后一桶后变为 0xff。"""
    counter = int(ram[0x9750])
    return 55 if counter <= 12 else 70
