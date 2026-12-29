"""Build a standalone editing exercise with synthetic vector scenes and preset boxes."""
import base64
from random import Random

from review_hd import page, sha, ROOT


def scene(index, title, cars, people, task):
    rng = Random(index)
    drawing = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="660">']
    boxes = []

    def rect(x, y, w, h, color, radius=0):
        drawing.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="#{color}"/>')

    def dot(x, y, radius, color):
        drawing.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="#{color}"/>')

    rect(0, 0, 1200, 660, "576269")
    for x in [0, 765]:
        for y in [-50, 460]:
            rect(x-4, y-4, 443, 258, "e6e4d9", 36)
            rect(x, y, 435, 250, "babbb5", 33)
            rect(x+4, y+4, 344, 187, "7c996d", 25)
            for i in range(14):
                tx, ty = x+28+rng.randrange(295), y+25+rng.randrange(137)
                dot(tx+9, ty+12, 23, "4e6452")
                dot(tx, ty, 22, rng.choice(["436952", "60865b", "73995e"]))
                dot(tx-5, ty-6, 14, "85a668")
            for px in range(x+22, x+345, 32):
                rect(px, y+194, 1, 52, "a7aba5")
    for x in (0, 774):
        for y in (325, 333):
            rect(x, y, 426, 3, "efca79")
        for y in (263, 393):
            for a in range(x+8, x+421, 64):
                rect(a, y, 29, 3, "dadfdf")
    for y in (0, 467):
        for x in (595, 604):
            rect(x, y, 3, 193, "efca79")
        for x in (520, 679):
            for a in range(y+8, y+190, 58):
                rect(x, a, 3, 28, "dadfdf")
    for x in (452, 717):
        for y in range(215, 455, 18):
            rect(x, y, 32, 9, "dce2dc")
    for y in (152, 477):
        for x in range(450, 756, 18):
            rect(x, y, 10, 31, "dce2dc")
    for j, (x, y, vertical) in enumerate(cars):
        angle = 90 if vertical else 0
        color = ["e2e6e7", "d58952", "93b8ce", "eeeee6", "be5c4e", "aab5bd"][j % 6]
        drawing.append(f'<g transform="translate({x} {y}) rotate({angle})">')
        rect(-37, -14, 82, 36, "394954", 9)
        rect(-40, -18, 80, 36, color, 8)
        rect(-28, -15, 51, 30, "314556", 6)
        rect(-18, -14, 29, 28, color, 3)
        for off in [-14, 8]:
            rect(35, off, 4, 6, "fff2c3")
            rect(-40, off, 4, 6, "a82f31")
        drawing.append('</g>')
        w, h = (23, 45) if vertical else (45, 23)
        cls = 0 if index == 3 and j == 0 else 1
        boxes.append([x-w, y-h, x+w, y+h, .85, cls, 0])
    for j, (x, y) in enumerate(people):
        dot(x+4, y+8, 8, "505c60")
        dot(x+7, y+13, 5, "505c60")
        rect(x-8, y-5, 16, 11, ["dc6946", "275d9a", "e1ba42"][j % 3], 5)
        dot(x, y-2, 5, "43322f")
        if index != 1 or j != 0:
            boxes.append([x-11, y-10, x+11, y+12, .74, 0, 0])
    if index == 2:
        boxes.append([670, 300, 720, 334, .38, 1, 0])
    drawing.append('</svg>')
    raw = ''.join(drawing).encode()
    svg = "data:image/svg+xml;base64," + base64.b64encode(raw).decode()
    return dict(rank=index, name=title, sha=sha(raw), wh=[1200, 660], boxes=boxes,
                weak=0, empty=0, thumbnail=svg, task=task)


def build():
    rows = [
        scene(1, "路口 · 补一个行人框",
              [(140, 292, 0), (321, 236, 0), (482, 73, 1), (832, 364, 0),
               (1048, 236, 0), (604, 364, 0), (718, 586, 1), (248, 426, 0), (970, 424, 0)],
              [(468, 316), (399, 159), (649, 168), (796, 511), (811, 529), (379, 486)],
              "左侧斑马线上有一名红衣行人。点「＋ 行人」拖框，确认后点「完成复核」。"),
        scene(2, "路口 · 删除误报",
              [(567, 267, 1), (90, 424, 0), (1002, 296, 0), (630, 573, 1)],
              [(735, 287), (379, 122)], "路口中心偏右有一个空框，选中它并点「删框」。"),
        scene(3, "路口 · 纠正分类",
              [(590, 296, 0), (138, 233, 0), (396, 425, 0), (698, 71, 1), (919, 360, 0)],
              [(420, 119), (400, 140), (735, 378)], "路口中间的白车被标成行人，点框后选「改类别」。"),
    ]
    text = page(rows, len(rows), dict(profile="standard", cut=[.25, .25], size=1600))
    text = text.replace('data.hint+" · 弱候选 "+r.weak+" 个"', 'r.task')
    text = text.replace('"本地批次 · "+items.length+" 张"', '"交互练习 · 合成场景与预设框"')
    text = text.replace("demo:data.demo,reviewed", "demo:true,reviewed")
    text = text.replace('r.boxes.length+" 框 · "+r.weak+" 弱候选"', 'r.name.split(" · ")[1]')
    text = text.replace('a.download="review-"', 'a.download="demo-"')
    (ROOT / "v4/Demo.html").write_text(text, encoding="utf8")


if __name__ == "__main__":
    build()
