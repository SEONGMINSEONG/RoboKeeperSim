"""앱 아이콘 (256x256 PNG, numpy 만으로): 짙은 둥근 사각형 + 골문 + 공 + 키퍼 막대. 사용: make_icon.py OUT.png"""
import struct
import sys
import zlib

import numpy as np

S = 256
yy, xx = np.mgrid[0:S, 0:S].astype(float)
img = np.zeros((S, S, 4), np.uint8)
# 둥근 사각형 마스크 (반지름 28)
r = 28
cx = np.clip(xx, r, S - 1 - r)
cy = np.clip(yy, r, S - 1 - r)
mask = np.hypot(xx - cx, yy - cy) <= r
img[mask] = (20, 26, 36, 255)
def rect(x0, y0, x1, y1, col):
    img[int(y0):int(y1), int(x0):int(x1)] = col
# 골문 (흰 틀)
rect(40, 70, 48, 190, (235, 238, 245, 255)); rect(208, 70, 216, 190, (235, 238, 245, 255)); rect(40, 64, 216, 72, (235, 238, 245, 255))
# 바닥선
rect(28, 190, 228, 196, (120, 130, 150, 255))
# 키퍼 몸통 (기울어진 파란 막대)
ang = np.radians(-28)
px, py = 128, 186
u = (xx - px) * np.cos(ang) + (yy - py) * np.sin(ang)
v = -(xx - px) * np.sin(ang) + (yy - py) * np.cos(ang)
body = (np.abs(v) < 13) & (u < 8) & (u > -118) & mask
img[body] = (77, 163, 255, 255)
# 공
ball = np.hypot(xx - 186, yy - 118) <= 20
img[ball] = (255, 184, 60, 255)
img[np.hypot(xx - 186, yy - 118) <= 7] = (20, 26, 36, 255)
def png(path, a):
    raw = b''.join(b'\x00' + a[i].tobytes() for i in range(a.shape[0]))
    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    hdr = struct.pack('>IIBBBBB', a.shape[1], a.shape[0], 8, 6, 0, 0, 0)
    open(path, 'wb').write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', hdr) + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))
png(sys.argv[1], img)
