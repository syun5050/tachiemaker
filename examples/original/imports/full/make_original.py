from pathlib import Path
from PIL import Image, ImageDraw

S = 2
W, H = 832, 1216
canvas = Image.new("RGB", (W * S, H * S), (255, 255, 255))
draw = ImageDraw.Draw(canvas)

def box(x0, y0, x1, y1):
    return (x0 * S, y0 * S, x1 * S, y1 * S)

def point(x, y):
    return (x * S, y * S)

def poly(points, fill, outline=None, width=0):
    draw.polygon([point(x, y) for x, y in points], fill=fill)
    if outline and width:
        draw.line([point(x, y) for x, y in points] + [point(*points[0])], fill=outline, width=width * S, joint="curve")

def line(points, fill, width):
    draw.line([point(x, y) for x, y in points], fill=fill, width=width * S, joint="curve")

def ellipse(x0, y0, x1, y1, fill, outline=None, width=0):
    draw.ellipse(box(x0, y0, x1, y1), fill=fill, outline=outline, width=width * S)

INK = (39, 37, 51)
HAIR = (45, 57, 82)
HAIR_DARK = (31, 40, 60)
HAIR_LIGHT = (87, 109, 143)
SKIN = (244, 202, 170)
SKIN_SHADE = (226, 169, 139)
BLOUSE = (246, 237, 220)
BLOUSE_SHADE = (219, 205, 183)
SKIRT = (48, 72, 102)
SKIRT_DARK = (36, 55, 82)
BOOT = (72, 48, 61)
TIGHTS = (61, 64, 82)
RIBBON = (165, 61, 70)

for y in range(H * S):
    t = y / (H * S - 1)
    draw.line([(0, y), (W * S, y)], fill=(int(247 - 24 * t), int(241 - 22 * t), int(230 - 20 * t)))

draw.rectangle(box(54, 94, 316, 536), fill=(196, 179, 155), outline=INK, width=3)
draw.rectangle(box(70, 110, 300, 520), fill=(199, 227, 238), outline=INK, width=2)
draw.rectangle(box(178, 110, 192, 520), fill=(196, 179, 155), outline=INK, width=2)
draw.rectangle(box(70, 305, 300, 319), fill=(196, 179, 155), outline=INK, width=2)
ellipse(95, 160, 155, 190, (250, 250, 246))
ellipse(120, 150, 180, 180, (250, 250, 246))
ellipse(220, 220, 270, 245, (250, 250, 246))
draw.rectangle(box(70, 520, 300, 536), fill=(196, 179, 155), outline=INK, width=2)

draw.rectangle(box(0, 1020, W, H), fill=(213, 199, 181))
line([(0, 1020), (W, 1020)], INK, 3)
line([(0, 1080), (W, 1080)], (190, 174, 156), 2)

poly([(300, 240), (250, 380), (240, 650), (270, 880), (295, 985), (330, 915), (350, 1035), (385, 950), (416, 1060), (447, 950), (482, 1035), (502, 915), (537, 985), (562, 880), (592, 650), (582, 380), (532, 240)], HAIR, INK, 4)
poly([(300, 240), (250, 380), (240, 650), (270, 880), (295, 985), (315, 920), (300, 700), (310, 470), (330, 330)], HAIR_DARK)

draw.rounded_rectangle(box(368, 830, 414, 1060), radius=20, fill=TIGHTS, outline=INK, width=3)
draw.rounded_rectangle(box(426, 830, 472, 1060), radius=20, fill=TIGHTS, outline=INK, width=3)
draw.rounded_rectangle(box(356, 1010, 420, 1130), radius=18, fill=BOOT, outline=INK, width=3)
draw.rounded_rectangle(box(420, 1010, 484, 1130), radius=18, fill=BOOT, outline=INK, width=3)
draw.arc(box(360, 1030, 416, 1115), 200, 340, fill=(42, 29, 37), width=3)
draw.arc(box(424, 1030, 480, 1115), 200, 340, fill=(42, 29, 37), width=3)

poly([(335, 690), (575, 690), (610, 875), (525, 900), (416, 866), (307, 900), (222, 875)], SKIRT, INK, 4)
for x in (340, 416, 492, 568):
    line([(x, 705), (x + (x - 416) * 0.22, 878)], SKIRT_DARK, 2)
line([(300, 868), (532, 868)], SKIRT_DARK, 3)
line([(330, 692), (575, 692)], INK, 4)
draw.rounded_rectangle(box(350, 676, 482, 706), radius=8, fill=(60, 84, 114), outline=INK, width=3)

poly([(350, 440), (365, 425), (398, 448), (416, 470), (434, 448), (467, 425), (482, 440), (560, 480), (562, 610), (548, 712), (286, 712), (272, 610), (272, 480)], BLOUSE, INK, 4)
poly([(286, 712), (548, 712), (548, 688), (286, 688)], BLOUSE_SHADE, INK, 2)
line([(330, 500), (330, 680)], BLOUSE_SHADE, 2)
line([(502, 500), (502, 680)], BLOUSE_SHADE, 2)
line([(416, 480), (416, 690)], BLOUSE_SHADE, 2)
for y in (545, 600, 655):
    ellipse(410, y, 422, y + 12, (196, 174, 147), INK, 1)

poly([(350, 450), (286, 470), (255, 610), (296, 646), (330, 520)], BLOUSE, INK, 4)
poly([(482, 450), (550, 470), (590, 610), (552, 646), (510, 520)], BLOUSE, INK, 4)
draw.rounded_rectangle(box(250, 600, 306, 690), radius=16, fill=SKIN, outline=INK, width=3)
draw.rounded_rectangle(box(540, 600, 602, 690), radius=16, fill=SKIN, outline=INK, width=3)
ellipse(248, 675, 310, 742, SKIN, INK, 3)
ellipse(534, 675, 602, 742, SKIN, INK, 3)
for x0, x1 in [(256, 264), (274, 282), (292, 300), (306, 313)]:
    line([(x0, 714), (x1, 760)], SKIN, 7)
    line([(x0, 714), (x1, 760)], INK, 2)
for x0, x1 in [(542, 550), (560, 568), (578, 586), (594, 601)]:
    line([(x0, 714), (x1, 760)], SKIN, 7)
    line([(x0, 714), (x1, 760)], INK, 2)
line([(258, 690), (280, 704), (296, 700)], INK, 2)
line([(552, 700), (574, 690), (592, 696)], INK, 2)

draw.rounded_rectangle(box(392, 380, 440, 452), radius=14, fill=SKIN, outline=INK, width=3)
poly([(365, 438), (416, 482), (467, 438), (452, 510), (416, 498), (380, 510)], BLOUSE, INK, 3)
poly([(396, 500), (416, 486), (436, 500), (416, 520)], RIBBON, INK, 2)
poly([(416, 500), (392, 540), (410, 532)], RIBBON, INK, 2)
poly([(416, 500), (440, 540), (422, 532)], RIBBON, INK, 2)

ellipse(322, 185, 510, 422, SKIN, INK, 4)
ellipse(310, 292, 340, 340, SKIN, INK, 3)
ellipse(492, 292, 522, 340, SKIN, INK, 3)

poly([(320, 302), (330, 214), (366, 180), (416, 170), (466, 180), (502, 214), (512, 302), (490, 275), (480, 330), (460, 285), (444, 342), (422, 286), (404, 340), (386, 286), (366, 330), (348, 278), (334, 318)], HAIR, INK, 4)
poly([(330, 232), (380, 196), (416, 188), (452, 196), (500, 232), (490, 210), (450, 186), (416, 180), (380, 186), (340, 210)], HAIR_LIGHT)
poly([(322, 250), (300, 410), (292, 520), (322, 560), (348, 470), (342, 330)], HAIR, INK, 3)
poly([(510, 250), (534, 410), (542, 520), (512, 560), (486, 470), (492, 330)], HAIR, INK, 3)
poly([(306, 360), (300, 460), (312, 520), (330, 500), (334, 400)], HAIR_LIGHT)
poly([(526, 360), (532, 460), (520, 520), (502, 500), (498, 400)], HAIR_LIGHT)
line([(410, 182), (432, 152), (456, 140), (470, 150)], HAIR, 5)
line([(360, 286), (392, 278)], INK, 3)
line([(440, 278), (472, 286)], INK, 3)
for cx in (378, 454):
    ellipse(cx - 23, 304, cx + 23, 330, (255, 252, 247), INK, 2)
    ellipse(cx - 12, 301, cx + 12, 329, (62, 103, 142), INK, 2)
    ellipse(cx - 6, 303, cx + 6, 327, (29, 35, 54))
    ellipse(cx - 10, 305, cx - 3, 312, (255, 255, 255))
    draw.arc(box(cx - 25, 296, cx + 25, 324), 190, 350, fill=INK, width=3)
    line([(cx - 22, 337), (cx + 22, 337)], (213, 149, 144), 2)
line([(416, 340), (410, 354), (419, 356)], SKIN_SHADE, 2)
draw.arc(box(396, 360, 436, 388), 20, 160, fill=(160, 73, 78), width=3)
ellipse(348, 344, 370, 358, (238, 168, 160))
ellipse(466, 344, 488, 358, (238, 168, 160))
line([(302, 214), (326, 292)], HAIR_LIGHT, 3)

result = canvas.resize((W, H), Image.Resampling.LANCZOS)
out = Path("examples/original/imports/full/idle__neutral.png")
out.parent.mkdir(parents=True, exist_ok=True)
result.save(out, format="PNG")
print(out, result.size, result.mode)
