"""Pure-Python ISO/IEC 18004 QR Code terminal renderer and LAN IP discovery.

Zero external dependencies: encodes UTF-8 URLs (Byte mode, ECC Level L, Versions 1-6,
up to 134 bytes) and renders crisp Unicode half-block QR codes scannable directly from
Windows Terminal / PowerShell / CMD (UTF-8) by smartphone cameras.
"""

from __future__ import annotations

import socket
from typing import Optional

# Version specs for ECC Level L:
# version -> (size, total_cw, data_cw, ec_cw_per_block, num_blocks, alignment_centers)
_VERSION_SPECS: dict[int, tuple[int, int, int, int, int, tuple[int, ...]]] = {
    1: (21, 26, 19, 7, 1, ()),
    2: (25, 44, 34, 10, 1, (6, 18)),
    3: (29, 70, 55, 15, 1, (6, 22)),
    4: (33, 100, 80, 20, 1, (6, 26)),
    5: (37, 134, 108, 26, 1, (6, 30)),
    6: (41, 172, 136, 18, 2, (6, 34)),
}

# GF(256) with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D)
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
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coeff in enumerate(poly):
            nxt[j] ^= coeff
            nxt[j + 1] ^= _gf_mul(coeff, root)
        poly = nxt
    return poly


def _rs_compute_ec(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator_poly(ec_len)
    rem = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = rem[i]
        if coef != 0:
            for j in range(1, len(gen)):
                rem[i + j] ^= _gf_mul(gen[j], coef)
    return rem[len(data) :]


def _format_info_bits(ec_bits: int, mask_id: int) -> int:
    data = ((ec_bits & 0x3) << 3) | (mask_id & 0x7)
    rem = data << 10
    for shift in range(4, -1, -1):
        if rem & (1 << (shift + 10)):
            rem ^= 0x537 << shift
    return ((data << 10) | rem) ^ 0x5412


def _mask_cond(mask_id: int, r: int, c: int) -> bool:
    if mask_id == 0:
        return (r + c) % 2 == 0
    if mask_id == 1:
        return r % 2 == 0
    if mask_id == 2:
        return c % 3 == 0
    if mask_id == 3:
        return (r + c) % 3 == 0
    if mask_id == 4:
        return ((r // 2) + (c // 3)) % 2 == 0
    if mask_id == 5:
        return ((r * c) % 2) + ((r * c) % 3) == 0
    if mask_id == 6:
        return (((r * c) % 2) + ((r * c) % 3)) % 2 == 0
    return (((r + c) % 2) + ((r * c) % 3)) % 2 == 0


def _penalty_score(mat: list[list[bool]]) -> int:
    n = len(mat)
    score = 0
    # Rule 1: 5+ consecutive same-color modules in rows/cols
    for r in range(n):
        run = 1
        for c in range(1, n):
            if mat[r][c] == mat[r][c - 1]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    for c in range(n):
        run = 1
        for r in range(1, n):
            if mat[r][c] == mat[r - 1][c]:
                run += 1
            else:
                if run >= 5:
                    score += 3 + (run - 5)
                run = 1
        if run >= 5:
            score += 3 + (run - 5)
    # Rule 2: 2x2 uniform blocks
    for r in range(n - 1):
        for c in range(n - 1):
            v = mat[r][c]
            if v == mat[r][c + 1] == mat[r + 1][c] == mat[r + 1][c + 1]:
                score += 3
    # Rule 4: dark ratio balance
    dark = sum(1 for row in mat for cell in row if cell)
    pct = (dark * 100) // (n * n)
    score += (abs(pct - 50) // 5) * 10
    return score


def _place_format_info(mat: list[list[bool]], fmt: int) -> None:
    n = len(mat)
    # Top-left around finder (bits 0..14)
    tl_coords = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    # Split along bottom-left and top-right
    br_coords = [
        (n - 1, 8), (n - 2, 8), (n - 3, 8), (n - 4, 8), (n - 5, 8), (n - 6, 8), (n - 7, 8),
        (8, n - 8), (8, n - 7), (8, n - 6), (8, n - 5), (8, n - 4), (8, n - 3), (8, n - 2), (8, n - 1),
    ]
    for i in range(15):
        bit = bool((fmt >> (14 - i)) & 1)
        r1, c1 = tl_coords[i]
        r2, c2 = br_coords[i]
        mat[r1][c1] = bit
        mat[r2][c2] = bit


def encode_qr_matrix(text: str) -> list[list[bool]]:
    """Encode a UTF-8 string (up to 134 bytes) into a QR Code boolean matrix (True=dark)."""
    payload = text.encode("utf-8")
    ver = None
    for v, (_, _, data_cw, _, _, _) in _VERSION_SPECS.items():
        # Byte mode overhead: 4-bit mode + 8-bit count = 12 bits (2 bytes max overhead)
        if len(payload) <= data_cw - 2:
            ver = v
            break
    if ver is None:
        raise ValueError(f"QR payload too long ({len(payload)} bytes; max 134 bytes).")

    size, _total_cw, data_cw, ec_per_blk, num_blocks, align_centers = _VERSION_SPECS[ver]

    # Build bit stream: Mode 0100 (byte), 8-bit length, payload bytes, terminator, pad
    bits: list[int] = [0, 1, 0, 0]
    for shift in range(7, -1, -1):
        bits.append((len(payload) >> shift) & 1)
    for b in payload:
        for shift in range(7, -1, -1):
            bits.append((b >> shift) & 1)

    max_bits = data_cw * 8
    term_len = min(4, max_bits - len(bits))
    bits.extend([0] * term_len)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        data_bytes.append(val)

    pad_cycle = (0xEC, 0x11)
    p_idx = 0
    while len(data_bytes) < data_cw:
        data_bytes.append(pad_cycle[p_idx & 1])
        p_idx += 1

    # Split into RS blocks & interleave
    blk_len = data_cw // num_blocks
    data_blocks = [data_bytes[i * blk_len : (i + 1) * blk_len] for i in range(num_blocks)]
    ec_blocks = [_rs_compute_ec(blk, ec_per_blk) for blk in data_blocks]

    codewords: list[int] = []
    for i in range(blk_len):
        for blk in data_blocks:
            codewords.append(blk[i])
    for i in range(ec_per_blk):
        for ec in ec_blocks:
            codewords.append(ec[i])

    # Build function pattern matrix & reservation mask
    base = [[False] * size for _ in range(size)]
    func = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: bool) -> None:
        if 0 <= r < size and 0 <= c < size:
            base[r][c] = val
            func[r][c] = True

    def _draw_finder(tr: int, tc: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = tr + dr, tc + dc
                if 0 <= r < size and 0 <= c < size:
                    in_outer = 0 <= dr <= 6 and 0 <= dc <= 6
                    on_border = dr in (0, 6) or dc in (0, 6)
                    in_core = 2 <= dr <= 4 and 2 <= dc <= 4
                    _set_func(r, c, in_outer and (on_border or in_core))

    _draw_finder(0, 0)
    _draw_finder(0, size - 7)
    _draw_finder(size - 7, 0)

    # Alignment patterns
    for ar in align_centers:
        for ac in align_centers:
            if (ar <= 8 and ac <= 8) or (ar <= 8 and ac >= size - 9) or (ar >= size - 9 and ac <= 8):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dark = max(abs(dr), abs(dc)) != 1
                    _set_func(ar + dr, ac + dc, dark)

    # Timing patterns
    for i in range(8, size - 8):
        _set_func(6, i, i % 2 == 0)
        _set_func(i, 6, i % 2 == 0)

    # Dark module & reserve format info areas
    _set_func(4 * ver + 9, 8, True)
    for i in range(9):
        if i != 6:
            if not func[8][i]:
                func[8][i] = True
            if not func[i][8]:
                func[i][8] = True
    for i in range(8):
        func[8][size - 1 - i] = True
        if i < 7:
            func[size - 1 - i][8] = True

    # Place data bits in upward/downward zig-zag
    all_bits: list[bool] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            all_bits.append(bool((cw >> shift) & 1))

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
                if not func[r][c]:
                    base[r][c] = all_bits[bit_idx] if bit_idx < len(all_bits) else False
                    bit_idx += 1
        upward = not upward
        col -= 2

    # Choose optimal mask (0..7)
    best_mat: Optional[list[list[bool]]] = None
    best_score = 10**9
    for mask_id in range(8):
        cand = [row[:] for row in base]
        for r in range(size):
            for c in range(size):
                if not func[r][c] and _mask_cond(mask_id, r, c):
                    cand[r][c] = not cand[r][c]
        fmt = _format_info_bits(0b01, mask_id)  # ECC Level L = 01
        _place_format_info(cand, fmt)
        sc = _penalty_score(cand)
        if sc < best_score:
            best_score = sc
            best_mat = cand

    assert best_mat is not None
    return best_mat


def render_qr_terminal(text: str, *, quiet: int = 2, invert: bool = False) -> str:
    """Render a compact Unicode half-block QR code for dark/light terminals.

    By default (`invert=False`), prints bright white background blocks so phone cameras
    scan effortlessly against dark Windows Terminal / PowerShell backgrounds.
    """
    mat = encode_qr_matrix(text)
    n = len(mat)
    full_n = n + quiet * 2
    grid: list[list[bool]] = [[False] * full_n for _ in range(full_n)]
    for r in range(n):
        for c in range(n):
            grid[r + quiet][c + quiet] = mat[r][c]

    # Map module darkness to foreground character visibility:
    # On dark terminals, foreground glyph is white and background is dark.
    # So to produce dark QR modules on a white quiet-zone paper, light=foreground(True), dark=background(False).
    lines: list[str] = []
    for r in range(0, full_n, 2):
        row_chars: list[str] = []
        for c in range(full_n):
            top_dark = grid[r][c]
            bot_dark = grid[r + 1][c] if (r + 1) < full_n else False
            top_lit = top_dark if invert else (not top_dark)
            bot_lit = bot_dark if invert else (not bot_dark)
            if top_lit and bot_lit:
                row_chars.append("█")
            elif top_lit and not bot_lit:
                row_chars.append("▀")
            elif not top_lit and bot_lit:
                row_chars.append("▄")
            else:
                row_chars.append(" ")
        lines.append("".join(row_chars))
    return "\n".join(lines)


def detect_lan_ip() -> str:
    """Detect the active LAN IPv4 address of this PC without sending network traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        host_ip = socket.gethostbyname(socket.gethostname())
        if host_ip and not host_ip.startswith("127."):
            return host_ip
    except Exception:
        pass
    return "127.0.0.1"


def format_mobile_startup_banner(
    *,
    host: str,
    port: int,
    pin_enabled: bool,
    lan_ip: Optional[str] = None,
) -> str:
    """Build a console startup banner with LAN mobile URL and scannable terminal QR code."""
    ip = lan_ip or (detect_lan_ip() if host in ("0.0.0.0", "::", "") else host)
    mobile_url = f"http://{ip}:{port}/mobile"
    local_url = f"http://127.0.0.1:{port}"
    qr = render_qr_terminal(mobile_url)
    pin_line = "ON (4-6자리 PIN 잠금 활성 · 로컬 127.0.0.1 생략)" if pin_enabled else "OFF (공유기/외부 접속 시 --pin 또는 .env 권장)"
    return "\n".join(
        [
            "",
            "============================================================",
            "  aperture-style-lab · Mobile RLHF/DPO Voting Studio",
            "============================================================",
            f"  PC 스튜디오 : {local_url}",
            f"  폰 LAN 주소 : {mobile_url}",
            f"  PIN 보호    : {pin_line}",
            "------------------------------------------------------------",
            "  스마트폰 카메라로 아래 QR코드를 스캔하면 바로 열립니다:",
            "",
            qr,
            "",
            "============================================================",
            "",
        ]
    )
