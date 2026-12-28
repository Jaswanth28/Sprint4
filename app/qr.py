"""Zero-dependency pure-Python ISO/IEC 18004 QR Code SVG generator.

Supports Byte mode, Error Correction Level M, Versions 1-6 (up to 106 UTF-8 bytes).
"""

from __future__ import annotations

from xml.sax.saxutils import escape

# Version -> (total_codewords, ec_codewords_per_block, group1_blocks, group1_data, group2_blocks, group2_data)
# Source: ISO/IEC 18004 Table 9 for Error Correction Level M.
_VERSION_SPECS: dict[int, tuple[int, int, int, int, int, int]] = {
    1: (26, 10, 1, 16, 0, 0),
    2: (44, 16, 1, 28, 0, 0),
    3: (70, 26, 1, 44, 0, 0),
    4: (100, 18, 2, 32, 0, 0),
    5: (134, 24, 2, 43, 0, 0),
    6: (172, 16, 4, 27, 0, 0),
}

# Alignment pattern centers per version (ISO/IEC 18004 Annex E).
_ALIGNMENT_CENTERS: dict[int, tuple[int, ...]] = {
    1: (),
    2: (6, 18),
    3: (6, 22),
    4: (6, 26),
    5: (6, 30),
    6: (6, 34),
}

# ECC Level M indicator bits = 00
_ECC_M_FORMAT_BITS = 0b00

# Precompute GF(256) log/exp tables for primitive polynomial 0x11d.
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    poly = [1]
    for i in range(degree):
        next_poly = [0] * (len(poly) + 1)
        root = _GF_EXP[i]
        for j, coef in enumerate(poly):
            next_poly[j] ^= coef
            next_poly[j + 1] ^= _gf_mul(coef, root)
        poly = next_poly
    return poly


def _rs_encode(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator_poly(ec_len)
    rem = list(data) + [0] * ec_len
    for i in range(len(data)):
        factor = rem[i]
        if factor != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], factor)
    return rem[len(data) :]


def _choose_version(byte_len: int) -> int:
    # Byte mode: 4-bit mode + 8-bit char count (versions 1-9) + 8*byte_len data bits.
    for ver in range(1, 7):
        _, _, g1_blocks, g1_data, g2_blocks, g2_data = _VERSION_SPECS[ver]
        total_data_codewords = g1_blocks * g1_data + g2_blocks * g2_data
        max_bytes = total_data_codewords - 2  # 4 + 8 bits = 1.5 bytes -> rounded up to 2 bytes
        if byte_len <= max_bytes:
            return ver
    raise ValueError(
        f"QR payload length ({byte_len} bytes) exceeds Version 6 ECC-M capacity (106 bytes)."
    )


def _encode_data_codewords(payload: bytes, version: int) -> list[int]:
    _, _, g1_blocks, g1_data, g2_blocks, g2_data = _VERSION_SPECS[version]
    total_data = g1_blocks * g1_data + g2_blocks * g2_data

    bits: list[int] = []

    def _append_bits(value: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((value >> shift) & 1)

    _append_bits(0b0100, 4)  # Byte mode indicator
    _append_bits(len(payload), 8)  # Character count (8 bits for versions 1-9)
    for b in payload:
        _append_bits(b, 8)

    total_bits = total_data * 8
    terminator_len = min(4, total_bits - len(bits))
    _append_bits(0, terminator_len)

    while len(bits) % 8 != 0:
        bits.append(0)

    codewords = [
        int("".join(str(bit) for bit in bits[i : i + 8]), 2)
        for i in range(0, len(bits), 8)
    ]

    pad_bytes = (0xEC, 0x11)
    pad_idx = 0
    while len(codewords) < total_data:
        codewords.append(pad_bytes[pad_idx % 2])
        pad_idx += 1

    return codewords


def _build_final_codewords(data_codewords: list[int], version: int) -> list[int]:
    _, ec_len, g1_blocks, g1_data, g2_blocks, g2_data = _VERSION_SPECS[version]
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []

    offset = 0
    for _ in range(g1_blocks):
        block = data_codewords[offset : offset + g1_data]
        offset += g1_data
        data_blocks.append(block)
        ec_blocks.append(_rs_encode(block, ec_len))
    for _ in range(g2_blocks):
        block = data_codewords[offset : offset + g2_data]
        offset += g2_data
        data_blocks.append(block)
        ec_blocks.append(_rs_encode(block, ec_len))

    result: list[int] = []
    max_data_len = max(len(b) for b in data_blocks)
    for i in range(max_data_len):
        for block in data_blocks:
            if i < len(block):
                result.append(block[i])
    for i in range(ec_len):
        for ec in ec_blocks:
            result.append(ec[i])
    return result


def _format_bits(mask: int) -> int:
    data = (_ECC_M_FORMAT_BITS << 3) | mask
    rem = data << 10
    for i in range(14, 9, -1):
        if (rem >> i) & 1:
            rem ^= 0x537 << (i - 10)
    return ((data << 10) | rem) ^ 0x5412


def _make_base_matrix(version: int) -> tuple[list[list[bool]], list[list[bool]]]:
    size = 17 + 4 * version
    modules = [[False] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            modules[r][c] = val
            is_func[r][c] = True

    def _place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                if 0 <= dr <= 6 and 0 <= dc <= 6:
                    dark = (
                        dr in (0, 6)
                        or dc in (0, 6)
                        or (2 <= dr <= 4 and 2 <= dc <= 4)
                    )
                    _set_func(r, c, dark)
                else:
                    _set_func(r, c, False)

    _place_finder(0, 0)
    _place_finder(0, size - 7)
    _place_finder(size - 7, 0)

    # Timing patterns
    for i in range(8, size - 8):
        dark = (i % 2) == 0
        _set_func(6, i, dark)
        _set_func(i, 6, dark)

    # Alignment patterns
    centers = _ALIGNMENT_CENTERS[version]
    for r_center in centers:
        for c_center in centers:
            if (r_center == 6 and c_center == 6) or (
                r_center == 6 and c_center == centers[-1]
            ) or (r_center == centers[-1] and c_center == 6):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = max(abs(dr), abs(dc)) in (0, 2)
                    _set_func(r_center + dr, c_center + dc, dark)

    # Dark module
    _set_func(4 * version + 9, 8, True)

    # Reserve format info areas
    for i in range(9):
        if i != 6:
            is_func[8][i] = True
            is_func[i][8] = True
    for i in range(8):
        is_func[8][size - 1 - i] = True
    for i in range(7):
        is_func[size - 1 - i][8] = True

    return modules, is_func


def _place_codewords(
    modules: list[list[bool]], is_func: list[list[bool]], codewords: list[int]
) -> None:
    size = len(modules)
    bits: list[bool] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bits.append(bool((cw >> shift) & 1))

    bit_idx = 0
    upward = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[r][c]:
                    if bit_idx < len(bits):
                        modules[r][c] = bits[bit_idx]
                        bit_idx += 1
                    else:
                        modules[r][c] = False
        upward = not upward
        col -= 2


def _mask_condition(mask: int, r: int, c: int) -> bool:
    if mask == 0:
        return (r + c) % 2 == 0
    if mask == 1:
        return r % 2 == 0
    if mask == 2:
        return c % 3 == 0
    if mask == 3:
        return (r + c) % 3 == 0
    if mask == 4:
        return (r // 2 + c // 3) % 2 == 0
    if mask == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _apply_format_bits(modules: list[list[bool]], mask: int) -> None:
    size = len(modules)
    fmt = _format_bits(mask)

    def _bit(i: int) -> bool:
        return bool((fmt >> i) & 1)

    # Top-left copy
    for i in range(6):
        modules[8][i] = _bit(14 - i)
    modules[8][7] = _bit(8)
    modules[8][8] = _bit(7)
    modules[7][8] = _bit(6)
    for i in range(6):
        modules[5 - i][8] = _bit(5 - i)

    # Bottom-left & top-right copy
    for i in range(7):
        modules[size - 1 - i][8] = _bit(14 - i)
    for i in range(8):
        modules[8][size - 8 + i] = _bit(7 - i)


def _penalty_score(modules: list[list[bool]]) -> int:
    size = len(modules)
    score = 0

    # Rule 1: runs of 5+ same-colored modules in rows and columns
    for r in range(size):
        run = 1
        for c in range(1, size):
            if modules[r][c] == modules[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(size):
        run = 1
        for r in range(1, size):
            if modules[r][c] == modules[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)

    # Rule 2: 2x2 blocks of same color
    for r in range(size - 1):
        for c in range(size - 1):
            val = modules[r][c]
            if (
                modules[r][c + 1] == val
                and modules[r + 1][c] == val
                and modules[r + 1][c + 1] == val
            ):
                score += 3

    # Rule 3: finder-like patterns
    p1 = (True, False, True, True, True, False, True, False, False, False, False)
    p2 = (False, False, False, False, True, False, True, True, True, False, True)
    for r in range(size):
        for c in range(size - 10):
            seq = tuple(modules[r][c : c + 11])
            if seq == p1 or seq == p2:
                score += 40
    for c in range(size):
        for r in range(size - 10):
            seq = tuple(modules[r + k][c] for k in range(11))
            if seq == p1 or seq == p2:
                score += 40

    # Rule 4: dark module ratio balance
    dark = sum(1 for row in modules for cell in row if cell)
    pct = (dark * 100) / (size * size)
    score += int(abs(pct - 50) // 5) * 10
    return score


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode UTF-8 text into a QR code boolean matrix (True = dark module)."""
    payload = text.encode("utf-8")
    version = _choose_version(len(payload))
    data_cw = _encode_data_codewords(payload, version)
    final_cw = _build_final_codewords(data_cw, version)

    base, is_func = _make_base_matrix(version)
    _place_codewords(base, is_func, final_cw)

    best_matrix: list[list[bool]] | None = None
    best_score = 10**9
    size = len(base)
    for mask in range(8):
        cand = [row[:] for row in base]
        for r in range(size):
            for c in range(size):
                if not is_func[r][c] and _mask_condition(mask, r, c):
                    cand[r][c] = not cand[r][c]
        _apply_format_bits(cand, mask)
        s = _penalty_score(cand)
        if s < best_score:
            best_score = s
            best_matrix = cand
    return best_matrix  # type: ignore[return-value]


def render_qr_svg(text: str, *, box_size: int = 6, border: int = 3) -> str:
    """Render a crisp, standalone SVG QR code for the given text."""
    matrix = encode_qr_matrix(text)
    dim = len(matrix)
    total = (dim + 2 * border) * box_size
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" '
        f'width="{total}" height="{total}" role="img" '
        f'aria-label="QR code for {escape(text)}">',
        f'<rect width="{total}" height="{total}" fill="#ffffff"/>',
    ]
    path_cmds: list[str] = []
    for r, row in enumerate(matrix):
        y = (r + border) * box_size
        for c, dark in enumerate(row):
            if dark:
                x = (c + border) * box_size
                path_cmds.append(f"M{x},{y}h{box_size}v{box_size}h-{box_size}z")
    parts.append(f'<path d="{"".join(path_cmds)}" fill="#0f172a"/>')
    parts.append("</svg>")
    return "".join(parts)
