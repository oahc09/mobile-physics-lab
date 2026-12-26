
import csv, sys
from PIL import Image, ImageDraw
src = sys.argv[1]; dst = sys.argv[2]; title = sys.argv[3]
rows = list(csv.DictReader(open(src)))
W, H = 1200, 560
img = Image.new("RGB", (W, H), (18, 22, 32))
d = ImageDraw.Draw(img)
L, R, T, B = 70, 30, 50, 60
ts = [float(r["time_s"]) for r in rows]
pos = [float(r["position_px"]) for r in rows]
vel = [float(r["velocity_px_s"]) for r in rows]
tgt = [float(r["target_px"]) for r in rows]
tmax = max(ts)
ymax = max(max(abs(p) for p in pos), max(abs(x) for x in tgt), 1.0) * 1.1
vmax = max(abs(v) for v in vel) * 1.1
def X(t): return L + (W - L - R) * t / tmax
def Y(p): return T + (H - T - B) * (0.5 - p / (2 * ymax))
def Yv(v): return T + (H - T - B) * (0.5 - v / (2 * vmax))
for k in range(-4, 5):
    y = Y(ymax * k / 4)
    d.line([(L, y), (W - R, y)], fill=(40, 46, 62))
    d.text((8, y - 6), "%d" % int(round(ymax * k / 4)), fill=(170, 180, 200))
for k in range(0, int(tmax) + 1):
    d.line([(X(k), T), (X(k), H - B)], fill=(40, 46, 62))
    d.text((X(k) - 6, H - B + 8), "%ds" % k, fill=(170, 180, 200))
# target staircase
pts = []
prev = 0.0
for t, g in zip(ts, tgt):
    pts.append((X(t), Y(prev))); pts.append((X(t), Y(g))); prev = g
d.line(pts, fill=(130, 130, 150), width=1)
d.line([(X(t), Yv(v)) for t, v in zip(ts, vel)], fill=(90, 120, 170), width=1)
seg = []
for i, r in enumerate(rows):
    col = (255, 200, 90) if r["tracking"] == "1" else (120, 220, 160)
    if i > 0:
        pc = (255, 200, 90) if rows[i-1]["tracking"] == "1" else (120, 220, 160)
        d.line([(X(ts[i-1]), Y(pos[i-1])), (X(ts[i]), Y(pos[i]))], fill=pc, width=3)
for i, r in enumerate(rows):
    if r["interrupt"] != "0":
        c = (255, 110, 110) if r["interrupt"] == "1" else (120, 190, 255)
        x, y = X(ts[i]), Y(pos[i])
        d.ellipse([x-6, y-6, x+6, y+6], outline=c, width=2)
    if r["tracking"] == "0" and i > 0 and rows[i-1]["tracking"] == "1":
        x, y = X(ts[i]), Y(pos[i])
        d.ellipse([x-7, y-7, x+7, y+7], outline=(255, 230, 120), width=2)
d.text((L, 12), title, fill=(230, 235, 245))
d.text((L, 28), "green = spring position (px)   yellow = finger tracking (rubber band)   grey = target   blue-grey thin = velocity (scaled)   red circle = retarget   blue circle = fling   yellow circle = release", fill=(170, 190, 220))
img.save(dst)
print(dst)
