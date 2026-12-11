"""Minimal OptiTrack Motive NatNet client for rigid bodies (Python 3.6+, stdlib + numpy).

Motive streams frames over UDP: multicast to 239.255.42.99:1511 by default, or unicast
to clients that connect on the command port (1510). This client
  * sends NAT_CONNECT to the server's command port and reads NAT_SERVERINFO, which
    gives the NatNet protocol version (Motive 3.0 -> 4.0, Motive 3.1 -> 4.1);
  * receives NAT_FRAMEOFDATA packets (multicast data socket, and also the command
    socket, which is where unicast frames arrive), sends keep-alives in unicast;
  * parses only what it needs: frame number and rigid bodies (id, position,
    orientation, tracking-valid flag). Sections after the rigid bodies are ignored.

Packet layout (little endian), after the 4-byte header (uint16 message id, uint16 size):
  int32 frame number
  marker sets: int32 count [int32 byte size, NatNet >= 4.1]
               per set: null-terminated name, int32 n, n x 3 float32
  legacy markers: int32 count [int32 byte size, >= 4.1], count x 3 float32
  rigid bodies: int32 count [int32 byte size, >= 4.1]
               per body: int32 id, 3 float32 position, 4 float32 quaternion (x, y, z, w),
               [< 3.0: marker block], [>= 2.0: float32 mean error],
               [>= 2.6: int16 params, bit 0 = tracking valid]

Positions are converted to a z-up world (see `up_axis`); quaternions to (w, x, y, z).
"""

import select
import socket
import struct
import threading
import time

import numpy as np

NAT_CONNECT = 0
NAT_SERVERINFO = 1
NAT_FRAMEOFDATA = 7
NAT_KEEPALIVE = 10
_FRAME_ID = struct.pack("<H", NAT_FRAMEOFDATA)

# Y-up (Motive's default) -> Z-up: rotate +90 deg about x: (x, y, z) -> (x, -z, y).
_Y_TO_Z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def _quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_to_quat(R):
    """(w, x, y, z) of a rotation matrix, w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def to_z_up(pos, quat_wxyz, up_axis="z", yaw_offset_deg=0.0):
    """Convert a Motive pose to the controller's z-up world and FLU body frame.

    up_axis: "z" if Motive streams Z-up, "y" for Motive's default Y-up (the body frame
    is converted the same way, so a rigid body created level and facing +x stays FLU).
    yaw_offset_deg rotates the body frame about its z axis, to correct a rigid body
    whose local x axis isn't the drone's front.
    """
    p = np.asarray(pos, dtype=float)
    R = _quat_to_mat(np.asarray(quat_wxyz, dtype=float))
    if up_axis == "y":
        p = _Y_TO_Z @ p
        R = _Y_TO_Z @ R @ _Y_TO_Z.T
    elif up_axis != "z":
        raise ValueError("up_axis must be 'z' or 'y'")
    if yaw_offset_deg:
        a = np.deg2rad(yaw_offset_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        R = R @ Rz
    return p, _mat_to_quat(R)


def _cstring(data, offset):
    end = data.index(b"\0", offset)
    return data[offset:end].decode("utf-8", "replace"), end + 1


def parse_frame(data, version=(4, 0)):
    """Parse a NAT_FRAMEOFDATA packet (header included).

    Returns (frame_number, [(id, pos(3), quat_wxyz(4), mean_error, tracking_valid), ...]).
    Raises ValueError on malformed packets (counts that are negative or larger than the
    packet could hold), so a bad packet can't send the parser backwards or loop for long.
    """
    msg_id, _ = struct.unpack_from("<HH", data, 0)
    if msg_id != NAT_FRAMEOFDATA:
        raise ValueError("not a frame packet (id %d)" % msg_id)
    v = tuple(version)
    sized = v >= (4, 1)
    size = len(data)

    def count(off, item_bytes):
        n, = struct.unpack_from("<i", data, off)
        if n < 0 or n * item_bytes > size - off:
            raise ValueError("implausible count %d at offset %d" % (n, off))
        return n

    off = 4
    frame, = struct.unpack_from("<i", data, off); off += 4

    n_sets = count(off, 5); off += 4        # a marker set needs at least 5 bytes
    if sized:
        off += 4
    for _ in range(n_sets):
        _, off = _cstring(data, off)
        n = count(off, 12); off += 4 + 12 * n

    n_legacy = count(off, 12); off += 4
    if sized:
        off += 4
    off += 12 * n_legacy

    n_rb = count(off, 32); off += 4
    if sized:
        off += 4
    bodies = []
    for _ in range(n_rb):
        rb_id, x, y, z, qx, qy, qz, qw = struct.unpack_from("<i7f", data, off); off += 32
        if v < (3, 0):
            nm = count(off, 12); off += 4 + 12 * nm
            if v >= (2, 0):
                off += 8 * nm
        err, valid = 0.0, True
        if v >= (2, 0):
            err, = struct.unpack_from("<f", data, off); off += 4
        if v >= (2, 6):
            params, = struct.unpack_from("<h", data, off); off += 2
            valid = bool(params & 0x01)
        bodies.append((rb_id, np.array([x, y, z]), np.array([qw, qx, qy, qz]), err, valid))
    return frame, bodies


def parse_server_info(data):
    """(app name, app version tuple, natnet version tuple) from NAT_SERVERINFO."""
    off = 4
    name = data[off:off + 256].split(b"\0", 1)[0].decode("utf-8", "replace")
    off += 256
    app = tuple(data[off:off + 4]); off += 4
    natnet = tuple(data[off:off + 4])
    return name, app, natnet


def connect_packet():
    payload = b"Ping\0" + bytes([4, 1, 0, 0])
    return struct.pack("<HH", NAT_CONNECT, len(payload)) + payload


REJOIN_AFTER_S = 0.1      # multicast silence before rejoining the group


class NatNetClient(object):
    """Background receiver keeping the latest pose of each rigid body.

    get(rb_id) -> dict(t, frame, pos, quat, valid) in the z-up world, or None.
    t is time.monotonic() at reception.
    """

    def __init__(self, server_ip, local_ip="0.0.0.0", multicast=True,
                 multicast_group="239.255.42.99", command_port=1510, data_port=1511,
                 up_axis="z", yaw_offset_deg=0.0, natnet_version=None, body_offsets=None):
        self.server_ip = server_ip
        self.local_ip = local_ip
        self.multicast = multicast
        self.group = multicast_group
        self.command_port = int(command_port)
        self.data_port = int(data_port)
        self.up_axis = up_axis
        self.yaw_offset_deg = float(yaw_offset_deg)
        # {rigid body id: (w, x, y, z)}: true body frame in the body frame Motive created
        self._body_offsets = {int(k): _quat_to_mat(np.asarray(v, dtype=float))
                              for k, v in (body_offsets or {}).items()}
        self.version = tuple(natnet_version) if natnet_version else None
        self.server_name = None
        self.frames = 0
        self.errors = 0
        self.rejoins = 0      # times the multicast group was rejoined after a silence
        self.skipped = 0      # old frames skipped because a newer one was already waiting
        self.rejected = 0     # packets from addresses other than server_ip
        self._server_addr = None
        self._latest = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = []

    # -------------------------------------------------------------- lifecycle
    def start(self):
        # Only accept packets from the configured Motive PC (resolved once).
        self._server_addr = socket.gethostbyname(self.server_ip)
        self.cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd.bind((self.local_ip, 0))
        self.cmd.settimeout(0.2)
        self.cmd.sendto(connect_packet(), (self.server_ip, self.command_port))
        self.data = None
        if self.multicast:
            d = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            d.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            d.bind(("", self.data_port))
            self._mreq = socket.inet_aton(self.group) + socket.inet_aton(self.local_ip)
            d.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, self._mreq)
            d.settimeout(REJOIN_AFTER_S)
            self.data = d
        for sock in [s for s in (self.cmd, self.data) if s is not None]:
            th = threading.Thread(target=self._rx, args=(sock,), daemon=True)
            th.start()
            self._threads.append(th)
        if not self.multicast:
            th = threading.Thread(target=self._keepalive, daemon=True)
            th.start()
            self._threads.append(th)
        return self

    def stop(self):
        self._stop.set()
        for th in self._threads:
            th.join(timeout=1.0)
        for sock in (getattr(self, "cmd", None), getattr(self, "data", None)):
            if sock is not None:
                sock.close()

    # ---------------------------------------------------------------- access
    def get(self, rb_id):
        with self._lock:
            s = self._latest.get(int(rb_id))
            return None if s is None else dict(s)

    def bodies(self):
        with self._lock:
            return {k: dict(v) for k, v in self._latest.items()}

    # --------------------------------------------------------------- threads
    def _rejoin(self, sock):
        """Leave and rejoin the multicast group, so the router forwards it to us again.

        On 2026-12-06 the cage router stopped forwarding Motive's multicast to the VOXL
        seconds after it joined, while other computers still got it; rejoining restored it.
        Unicast avoids this; here it has to recover before the mocap timeout (0.3 s).
        """
        for opt in (socket.IP_DROP_MEMBERSHIP, socket.IP_ADD_MEMBERSHIP):
            try:
                sock.setsockopt(socket.IPPROTO_IP, opt, self._mreq)
            except OSError:          # e.g. WiFi down: try again at the next timeout
                pass
        self.rejoins += 1

    def _keepalive(self):
        pkt = struct.pack("<HH", NAT_KEEPALIVE, 0)
        while not self._stop.wait(1.0):
            try:
                self.cmd.sendto(pkt, (self.server_ip, self.command_port))
            except OSError:
                pass

    def _rx(self, sock):
        behind = 0
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(65536)
            except socket.timeout:
                if sock is self.data and self.frames:
                    self._rejoin(sock)
                continue
            except OSError:
                # Closed by stop(), or a transient error (e.g. Windows reports an ICMP
                # port-unreachable from an earlier send as ConnectionResetError).
                if self._stop.is_set():
                    return
                continue
            if addr[0] != self._server_addr:
                self.rejected += 1          # not from the Motive PC: ignore
                continue
            # Behind? Skip to the newest frame. Working through a queue of old ones made
            # positions up to ~0.1 s late in flight while their age still read ~0.
            if (self.frames and data[:2] == _FRAME_ID and behind < 100
                    and select.select([sock], [], [], 0)[0]):
                behind += 1                 # capped, so a flood of packets can't blind us
                self.frames += 1
                self.skipped += 1
                continue
            behind = 0
            t = time.monotonic()
            if len(data) < 4:
                continue
            msg_id, = struct.unpack_from("<H", data, 0)
            try:
                if msg_id == NAT_SERVERINFO:
                    if self.server_name is None:     # accept the handshake only once
                        self.server_name, _, natnet = parse_server_info(data)
                        if self.version is None:
                            self.version = natnet[:2]
                elif msg_id == NAT_FRAMEOFDATA:
                    frame, bodies = parse_frame(data, self.version or (4, 0))
                    with self._lock:
                        for rb_id, pos, quat, err, valid in bodies:
                            p, q = to_z_up(pos, quat, self.up_axis, self.yaw_offset_deg)
                            if rb_id in self._body_offsets:
                                q = _mat_to_quat(_quat_to_mat(q) @ self._body_offsets[rb_id])
                            self._latest[rb_id] = {"t": t, "frame": frame, "pos": p,
                                                   "quat": q, "valid": valid, "error": err}
                    self.frames += 1
            except (struct.error, ValueError, IndexError):
                self.errors += 1
