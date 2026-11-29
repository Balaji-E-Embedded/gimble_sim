import struct
import zlib
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

MAGIC = 0x544F4E42       # "TONB"
FOOTER_MAGIC = 0x434D5421  # "CMT!"
BLOCK_SIZE = 4096

REC_SPI_IMU = 1
REC_CAN_MTR = 2
REC_GPS_UART = 3
REC_GPS_PPS = 4
REC_I2C_PWR = 5
REC_UDP_CAM = 6
REC_DROP = 7
REC_HEALTH = 8

REC_NAMES = {
    REC_SPI_IMU: "SPI_IMU_ENC",
    REC_CAN_MTR: "CAN_MOTOR",
    REC_GPS_UART: "GPS_UART",
    REC_GPS_PPS: "GPS_1PPS",
    REC_I2C_PWR: "I2C_PWR_TEMP",
    REC_UDP_CAM: "UDP_CAM_TRK",
    REC_DROP: "DROP_REPORT",
    REC_HEALTH: "HEALTH_BOOT",
}


@dataclass
class Record:
    rec_type: int
    ts_us: int
    seq: int
    payload: bytes

    def pack(self) -> bytes:
        # ts_us is up to 86,400 * 1,000,000 us -> uint64 ('Q')
        header = struct.pack("<BBQIHI", self.rec_type, 0, self.ts_us, self.seq, 0, len(self.payload))
        body = header + self.payload
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack("<I", crc)

    @staticmethod
    def unpack(buf: bytes, offset: int = 0) -> Tuple[Optional["Record"], int]:
        hdr_size = struct.calcsize("<BBQIHI")
        if offset + hdr_size + 4 > len(buf):
            return None, offset
        rec_type, _, ts_us, seq, _, plen = struct.unpack_from("<BBQIHI", buf, offset)
        end = offset + hdr_size + plen + 4
        if end > len(buf):
            return None, offset
        body = buf[offset : offset + hdr_size + plen]
        (crc_read,) = struct.unpack_from("<I", buf, offset + hdr_size + plen)
        crc_calc = zlib.crc32(body) & 0xFFFFFFFF
        if crc_read != crc_calc:
            return None, offset
        payload = buf[offset + hdr_size : offset + hdr_size + plen]
        return Record(rec_type, ts_us, seq, payload), end


class Timebase:
    def __init__(self, base_utc_sec_at_boot: int, ppm_drift: float = 0.4):
        self.base_utc_sec_at_boot = base_utc_sec_at_boot
        self.ppm_drift = ppm_drift
        self.gps_fix = True
        self.last_pps_mono_us = 0
        self.last_pps_utc_us = base_utc_sec_at_boot * 1_000_000

    def mono_us(self, ideal_us: int) -> int:
        return int(ideal_us * (1.0 + self.ppm_drift * 1e-6))

    def on_pps(self, mono_us: int, utc_us: int):
        self.last_pps_mono_us = mono_us
        self.last_pps_utc_us = utc_us

    def mono_to_utc_us(self, mono_us: int) -> int:
        return self.last_pps_utc_us + (mono_us - self.last_pps_mono_us)


class BoundedRingBuffer:
    def __init__(self, capacity_bytes: int):
        self.capacity_bytes = capacity_bytes
        self.used_bytes = 0
        self.queue: List[Record] = []
        self.dropped_records = 0
        self.dropped_bytes = 0

    def push(self, rec: Record) -> bool:
        encoded = rec.pack()
        if self.used_bytes + len(encoded) > self.capacity_bytes:
            self.dropped_records += 1
            self.dropped_bytes += len(encoded)
            return False
        self.queue.append(rec)
        self.used_bytes += len(encoded)
        return True

    def pop_batch(self, max_bytes: int) -> List[Record]:
        out = []
        bytes_taken = 0
        while self.queue:
            encoded_len = len(self.queue[0].pack())
            if bytes_taken + encoded_len > max_bytes and out:
                break
            rec = self.queue.pop(0)
            self.used_bytes -= encoded_len
            bytes_taken += encoded_len
            out.append(rec)
        return out


class StorageEngine:
    def __init__(self):
        self.blocks: List[bytearray] = []
        self.boot_count = 0
        self.block_seq = 0

    def _parse_block(self, blk: bytearray):
        if len(blk) != BLOCK_SIZE:
            return None
        magic, bseq, bcnt, payload_len = struct.unpack_from("<IQII", blk, 0)
        if magic != MAGIC or payload_len > BLOCK_SIZE - 28:
            return None
        footer_offset = 20 + payload_len
        footer_magic, crc = struct.unpack_from("<II", blk, footer_offset)
        if footer_magic != FOOTER_MAGIC:
            return None
        body = bytes(blk[:footer_offset])
        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
            return None
        return bseq, bcnt, payload_len, body[20:]

    def start_boot(self, reset_reason: str, ts_us: int) -> Record:
        self.boot_count += 1
        valid_blocks = []
        for blk in self.blocks:
            parsed = self._parse_block(blk)
            if parsed is None:
                continue
            bseq, _, _, _ = parsed
            valid_blocks.append(blk)
            self.block_seq = max(self.block_seq, bseq)
        self.blocks = valid_blocks
        self.block_seq += 1
        return Record(REC_HEALTH, ts_us, self.boot_count, f"BOOT:{reset_reason}".encode())

    def write_records(self, records: List[Record], cut_at_byte: Optional[int] = None) -> int:
        if not records:
            return 0
        payload = bytearray()
        for r in records:
            payload.extend(r.pack())
        plen = len(payload)
        if plen > BLOCK_SIZE - 28:
            raise ValueError("Batch exceeds single block payload")

        hdr = struct.pack("<IQII", MAGIC, self.block_seq, self.boot_count, plen)
        body = hdr + bytes(payload)
        crc = zlib.crc32(body) & 0xFFFFFFFF
        footer = struct.pack("<II", FOOTER_MAGIC, crc)
        full_block = bytearray(body + footer)
        full_block.extend(b"\xFF" * (BLOCK_SIZE - len(full_block)))

        if cut_at_byte is not None:
            self.blocks.append(bytearray(full_block[:cut_at_byte]))
            return cut_at_byte

        self.blocks.append(full_block)
        self.block_seq += 1
        return len(full_block)

    def read_all_records(self) -> Tuple[List[Record], int, List[int]]:
        recovered: List[Record] = []
        corrupt_blocks_discarded = 0
        block_seqs = []

        for blk in self.blocks:
            parsed = self._parse_block(blk)
            if parsed is None:
                corrupt_blocks_discarded += 1
                continue
            bseq, _, payload_len, payload_bytes = parsed
            block_seqs.append(bseq)
            cur = 0
            while cur < payload_len:
                rec, nxt = Record.unpack(payload_bytes, cur)
                if rec is None or nxt == cur:
                    break
                recovered.append(rec)
                cur = nxt

        missing_block_seqs = []
        for a, b in zip(block_seqs, block_seqs[1:]):
            if b != a + 1:
                missing_block_seqs.extend(range(a + 1, b))

        return recovered, corrupt_blocks_discarded, missing_block_seqs


def parse_query_time_to_us(query_str: str) -> int:
    """Accepts HH:MM, HH:MM:SS, or HH:MM:SS.mmm in 24-hour time (e.g. 1:12 or 14:32:01.250)."""
    s = query_str.strip()
    if "." in s:
        hms_part, frac_part = s.split(".", 1)
        frac_ms = float("0." + frac_part) * 1000.0
    else:
        hms_part = s
        frac_ms = 0.0

    parts = [int(p.strip()) for p in hms_part.split(":")]
    if len(parts) == 2:
        hh, mm = parts
        ss = 0
    elif len(parts) == 3:
        hh, mm, ss = parts
    else:
        raise ValueError("Use HH:MM or HH:MM:SS (24-hour format, e.g. 1:12 or 14:32)")

    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        raise ValueError("Time outside 24-hour range (00:00:00 to 23:59:59)")

    return ((hh * 3600 + mm * 60 + ss) * 1_000_000) + int(round(frac_ms * 1000.0))


def format_utc_us(utc_us: int) -> str:
    sec_of_day = (utc_us // 1_000_000) % 86400
    frac_ms = (utc_us % 1_000_000) / 1000.0
    hh = sec_of_day // 3600
    mm = (sec_of_day % 3600) // 60
    ss = sec_of_day % 60
    return f"{hh:02d}:{mm:02d}:{ss:02d}.{frac_ms:06.3f}"


def generate_24h_log(step_ms: int = 1000) -> Tuple[Timebase, StorageEngine]:
    """
    Simulates 24 hours (00:00:00 to 23:59:59) with 1 ms detail around 01:12 and 14:32.
    """
    tb = Timebase(base_utc_sec_at_boot=0, ppm_drift=0.4)
    storage = StorageEngine()
    buf = BoundedRingBuffer(capacity_bytes=65536)
    seqs: Dict[int, int] = {k: 0 for k in range(1, 9)}
    udp_seq = 1

    def next_seq(rt: int) -> int:
        seqs[rt] += 1
        return seqs[rt]

    buf.push(storage.start_boot("POWER_ON_24H", ts_us=0))

    total_ms = 24 * 3600 * 1000
    t_0112_ms = (1 * 3600 + 12 * 60) * 1000
    t_1432_ms = (14 * 3600 + 32 * 60) * 1000
    motor_spike_ms = t_0112_ms + 250

    ms = 0
    while ms < total_ms:
        sec_now = ms // 1000
        in_detail = (t_0112_ms <= ms <= t_0112_ms + 2000) or (t_1432_ms <= ms <= t_1432_ms + 2000)
        dt_ms = 1 if in_detail else step_ms

        t_us = tb.mono_us(ms * 1000)

        if ms % 1000 == 0:
            tb.on_pps(t_us, sec_now * 1_000_000)
            buf.push(Record(REC_GPS_PPS, t_us, next_seq(REC_GPS_PPS), b"1PPS_PULSE"))

        if ms == t_0112_ms + 500:
            tb.gps_fix = False
        if ms == t_0112_ms + 1200:
            tb.gps_fix = True
            buf.push(Record(REC_GPS_UART, t_us, next_seq(REC_GPS_UART), b"GPS_REACQUIRED_1KB_" + (b"G" * 1003)))

        vib_mg = 2150 if (motor_spike_ms + 1 <= ms <= motor_spike_ms + 40) else (950 if ms % 10000 == 0 else 110)
        imu_payload = struct.pack("<hhhhhhIB", 12, -4, vib_mg, 15, 2, -1, ms & 0xFFFFFFFF, 0x00)
        buf.push(Record(REC_SPI_IMU, t_us, next_seq(REC_SPI_IMU), imu_payload))

        if ms % 1000 == 0 or ms == motor_spike_ms or (in_detail and ms % 2 == 0):
            for axis_id in range(3):
                curr_ma = 4600 if (ms == motor_spike_ms and axis_id == 1) else 820
                can_payload = struct.pack("<BhhBBH", axis_id, curr_ma, 1180, 43, 0, 0)
                buf.push(Record(REC_CAN_MTR, t_us, next_seq(REC_CAN_MTR), can_payload))
        if ms == motor_spike_ms:
            buf.push(Record(REC_CAN_MTR, t_us, next_seq(REC_CAN_MTR), b"\x01FAULT_PEAK_CURRENT"))

        if ms % 1000 == 0 or (in_detail and ms % 100 == 0):
            hh = (sec_now // 3600) % 24
            mm = (sec_now % 3600) // 60
            ss = sec_now % 60
            nmea = f"$GNRMC,{hh:02d}{mm:02d}{ss:02d}.00,{'A' if tb.gps_fix else 'V'}".encode()
            buf.push(Record(REC_GPS_UART, t_us, next_seq(REC_GPS_UART), nmea))

        if ms % 1000 == 0 or (in_detail and ms % 10 == 0):
            pwr_payload = struct.pack("<HHhhI", 23900, 3180, 510, 480, 0)
            buf.push(Record(REC_I2C_PWR, t_us, next_seq(REC_I2C_PWR), pwr_payload))

        if ms % 1000 == 0 or (in_detail and ms % 10 == 0):
            udp_seq += 1
            if ms == t_0112_ms + 600:
                udp_seq += 2
            udp_payload = struct.pack("<II", udp_seq, sec_now) + (b"U" * 1016)
            buf.push(Record(REC_UDP_CAM, t_us, next_seq(REC_UDP_CAM), udp_payload))

        if ms % 5000 == 0 or ms == t_0112_ms + 500 or ms >= total_ms - dt_ms:
            if buf.dropped_records > 0:
                drop_msg = f"DROPPED:{buf.dropped_records}_RECS:{buf.dropped_bytes}_B".encode()
                storage.write_records([Record(REC_DROP, t_us, next_seq(REC_DROP), drop_msg)])
                buf.dropped_records = 0
                buf.dropped_bytes = 0

            cut_now = (ms == t_0112_ms + 500)
            while buf.used_bytes > 0:
                batch = buf.pop_batch(max_bytes=3500)
                if not batch:
                    break
                if cut_now:
                    storage.write_records(batch, cut_at_byte=120)
                    storage.write_records([storage.start_boot("POWER_CUT_0112", ts_us=t_us + 2000)])
                    cut_now = False
                    break
                storage.write_records(batch)

        ms += dt_ms

    return tb, storage


def query_exact_time(
    recovered: List[Record],
    tb: Timebase,
    time_query: str,
    window_sec: float = 1.0,
    max_rows: int = 30,
):
    center_utc_us = parse_query_time_to_us(time_query)
    half_win_us = int((window_sec * 1_000_000) / 2)
    start_utc_us = max(0, center_utc_us - half_win_us)
    end_utc_us = min(86_400 * 1_000_000, center_utc_us + half_win_us)

    # Sort by aligned UTC timestamp so exact ordering is clear
    with_utc = sorted(
        ((tb.mono_to_utc_us(r.ts_us), r) for r in recovered),
        key=lambda item: item[0],
    )

    in_window = [(u, r) for u, r in with_utc if start_utc_us <= u <= end_utc_us]
    exact_match = min(with_utc, key=lambda item: abs(item[0] - center_utc_us), default=None)

    print(f"\n=== 24H LOG QUERY: '{time_query}' | Window: {format_utc_us(start_utc_us)} .. {format_utc_us(end_utc_us)} ===")
    if exact_match is not None:
        ex_u, ex_r = exact_match
        diff_ms = (ex_u - center_utc_us) / 1000.0
        print(f"Nearest Record : {format_utc_us(ex_u)} ({diff_ms:+.3f} ms) | {REC_NAMES.get(ex_r.rec_type)} | seq={ex_r.seq}")
    print(f"Records in Window: {len(in_window)} (showing up to {max_rows})")

    for utc_us, r in in_window[:max_rows]:
        t_str = format_utc_us(utc_us)
        rname = REC_NAMES.get(r.rec_type, str(r.rec_type))
        if r.rec_type == REC_CAN_MTR and len(r.payload) == 9:
            axis_id, curr_ma, spd, temp, _, _ = struct.unpack("<BhhBBH", r.payload)
            detail = f"axis={axis_id} current={curr_ma}mA speed={spd} temp={temp}C"
        elif r.rec_type == REC_SPI_IMU and len(r.payload) == 17:
            _, _, vib_mg, _, _, _, _, _ = struct.unpack("<hhhhhhIB", r.payload)
            detail = f"z_vib={vib_mg}mg"
        elif r.rec_type == REC_UDP_CAM and len(r.payload) >= 8:
            u_seq, u_sec = struct.unpack_from("<II", r.payload, 0)
            detail = f"udp_seq={u_seq} src_sec={u_sec} ({len(r.payload)}B)"
        else:
            detail = repr(r.payload[:32])
        print(f"  {t_str} | {rname:12s} | seq={r.seq:06d} | {detail}")


def run_interactive_24h():
    print("Generating 24-hour gimbal log (00:00:00 to 23:59:59)...")
    tb, storage = generate_24h_log(step_ms=1000)
    recovered, torn_discarded, missing_blocks = storage.read_all_records()
    print(f"Ready: {len(recovered)} valid records | Torn discarded: {torn_discarded} | Missing block seqs: {missing_blocks}")

    # Default query for 1:12 so pressing Run shows immediate output
    query_exact_time(recovered, tb, "1:12", window_sec=1.0, max_rows=20)

    # Interactive loop in IDLE / terminal (type 'q' to quit)
    while True:
        try:
            user_t = input("\nEnter 24h time (e.g. 1:12 or 14:32:01) or 'q' to quit: ").strip()
        except EOFError:
            break
        if not user_t or user_t.lower() in ("q", "quit", "exit"):
            break
        try:
            query_exact_time(recovered, tb, user_t, window_sec=1.0, max_rows=25)
        except Exception as e:
            print(f"Invalid time format: {e}")


if __name__ == "__main__":
    run_interactive_24h()
