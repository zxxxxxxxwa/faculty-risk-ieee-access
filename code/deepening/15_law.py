"""Decode the six-category NEA July 2021 snapshot from the original legend and map.
State codes from pdftotext bounding boxes; color checked against the visible fills.
Locations of external microstate labels point to manually checked interior samples.
"""

from support import *
import subprocess, io
from PIL import Image
from bs4 import BeautifulSoup

ORIGINAL = F / "sources/NEA2022.pdf"
LEGEND = ["both", "cc_only", "four_year", "mutual", "prohibited", "partial"]
# Independent visual reading (including a zoom of the northeast and mid-Atlantic).
VISUAL = dict(
    both="CA CT DE FL HI IL IA KS ME MA MI MN MT NE NV NH NJ NM NY OH OR PA RI VT WA",
    cc_only="WI",
    four_year="AK DC",
    mutual="AL AZ CO ID IN KY LA MO ND OK UT WV WY",
    prohibited="AR GA MS NC SC SD TN TX VA",
    partial="MD",
)
# Points in the 1180-high rendering. Some small states are labeled outside the polygon.
POSITIONS = dict(
    HI=(119, 814),
    RI=(804, 613),
    NJ=(769, 652),
    DE=(764, 677),
    MD=(747, 679),
    DC=(741.7, 673.3),
    MA=(790, 603),
    VT=(776, 566),
    NH=(791, 585),
    CT=(789, 614),
    SC=(697, 772),
    ME=(814, 530),
    MI=(619, 615),
    WV=(685, 693),
    KY=(637, 712),
    FL=(711, 888),
)


def decode():
    assert src.sha(ORIGINAL) == src.metadata(ORIGINAL)["sha256"]
    cmd = ["pdftotext", "-bbox-layout", "-f", "20", "-l", "20", str(ORIGINAL), "-"]
    dom = BeautifulSoup(subprocess.run(cmd, check=True, capture_output=True).stdout, "html.parser")
    page = dom.select_one("page")
    assert "MAP CURRENT AS OF JULY 2021" in " ".join(page.get_text(" ").split())
    r = subprocess.run(
        ["pdftoppm", "-f", "20", "-l", "20", "-singlefile", "-scale-to", "4720", "-png", str(ORIGINAL)],
        check=True,
        capture_output=True,
    )
    im = np.array(Image.open(io.BytesIO(r.stdout)).convert("RGB")).astype("uint8")
    ratio = im.shape[0] / 1180

    def rgb(x, y):
        return im[int(round(ratio * y)), int(round(ratio * x))]

    palette = np.array([rgb(207, y) for y in (234, 264, 293, 324, 354, 383)], float)
    assert len(np.unique(palette, axis=0)) == 6
    manual = {s: k for k, v in VISUAL.items() for s in v.split()}
    assert set(manual) == src.STATES
    out = []
    for word in page.select("word"):
        code = word.text.strip()
        if code not in manual:
            continue
        if float(word["ymax"]) - float(word["ymin"]) > 8.7:
            continue

        def pos(axis):
            return (
                (float(word[axis + "min"]) + float(word[axis + "max"]))
                * 0.5
                * 1180
                / float(page["height"])
            )

        label = (pos("x"), pos("y"))
        x, y = POSITIONS.get(code, label)
        radius = 1 if code == "DC" else (2.5 if code in POSITIONS else 6.0)
        a, b = int(round(ratio * x)), int(round(ratio * y))
        h = int(np.floor(ratio * radius))
        pixels = im[b - h : b + h + 1, a - h : a + h + 1].reshape(-1, 3).astype(float)
        votes = np.count_nonzero(
            np.abs(pixels[:, None, :] - palette[None, :, :]).max(axis=2) < 8, axis=0
        )
        result = LEGEND[votes.argmax()]
        out.append(
            dict(
                STABBR=code,
                asof="2021-07",
                page=20,
                label_x=label[0],
                label_y=label[1],
                sample_x=x,
                sample_y=y,
                point="manual_anchor" if code in POSITIONS else "abbr_center",
                fill=" ".join(map(str, palette[votes.argmax()].astype(int))),
                votes=int(votes.max()),
                total_pixels=len(pixels),
                class_read=result,
                visual=manual[code],
                ok=result == manual[code] and votes.max() > 0.2 * len(pixels),
                public4=1 if result in ("four_year", "both") else (np.nan if result == "partial" else 0),
                only_ban=1
                if result in ("four_year", "both")
                else (0 if result == "prohibited" else np.nan),
            )
        )
    mat = pd.DataFrame(out).sort_values("STABBR")
    return mat, pd.DataFrame(
        dict(
            category=LEGEND,
            rgb=[" ".join(map(str, c.astype(int))) for c in palette],
            n=[len(VISUAL[k].split()) for k in LEGEND],
        )
    )


def main():
    a, b = decode()
    print(a.class_read.value_counts().to_string())
    print(a[~a.ok].to_string(index=False))
    assert a.ok.all() and set(a.STABBR) == src.STATES and len(a) == 51
    assert b.n.tolist() == [25, 1, 2, 13, 9, 1]
    write(a, "bargaining_map.csv", DATA)
    write(b, "bargaining_palette.csv", DATA)


if __name__ == "__main__":
    main()
