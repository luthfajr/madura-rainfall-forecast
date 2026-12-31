# src/digitise.py: read approximate daily forecast values from the paper's Figures 4, 6 and 8
#
# The paper's figures show, for each site, the actual rain (blue line, round markers) and the
# forecast (orange line, "x" markers) for every day of the test window, 1 Oct - 31 Dec 2023.
# The paper does not publish these forecast values, so we estimate them from the images:
#   1. the gridlines give the pixel position of known dates (x) and known rain values (y);
#   2. for each day, we find the centre of the orange "x" marker at that date's x position;
#   3. the marker's pixel row is converted to mm with the y calibration.
# The values are ESTIMATES read from a picture, not numbers published by the authors.
import numpy as np, pandas as pd
from PIL import Image

SITE_PANELS = {  # panel position in the 2x2 figure: (row, col)
    "bangkalan": (0, 0), "sampang": (0, 1), "pamekasan": (1, 0), "sumenep": (1, 1)}
Y_TICKS = {  # y-axis tick values printed on each panel (mm), bottom to top
    "bangkalan": [0, 50, 100, 150, 200, 250], "sampang": [0, 20, 40, 60, 80, 100, 120, 140],
    "pamekasan": [0, 20, 40, 60, 80, 100], "sumenep": [0, 20, 40, 60, 80, 100]}
X_TICK_DATES = ["2023-10-01", "2023-10-15", "2023-11-01", "2023-11-15",
                "2023-12-01", "2023-12-15", "2024-01-01"]
DATES = pd.date_range("2023-10-01", "2023-12-31", freq="D")
LINE_HALF_WIDTH = 1      # px: half the width of the plotted line (best match to the paper's RMSE)


def _groups(idx):
    """Merge neighbouring pixel indices (a gridline is 1-3 px thick) into their centres."""
    out, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] <= 2:
            cur.append(i)
        else:
            out.append(np.mean(cur)); cur = [i]
    out.append(np.mean(cur))
    return np.array(out)


def calibrate(img, site):
    """Pixel <-> value mapping for one panel, from its gridlines."""
    H, W, _ = img.shape
    r, c = SITE_PANELS[site]
    r0, r1, c0, c1 = r * H // 2, (r + 1) * H // 2, c * W // 2, (c + 1) * W // 2
    grid = np.abs(img[r0:r1, c0:c1] - 176).sum(axis=2) < 20          # light-grey gridlines
    cols = np.where(grid.sum(0) > 0.5 * grid.sum(0).max())[0]
    rows = np.where(grid.sum(1) > 0.5 * grid.sum(1).max())[0]
    xg, yg = _groups(cols) + c0, _groups(rows) + r0
    assert len(xg) == len(X_TICK_DATES), (site, xg)
    # x: days since 1 Oct 2023 -> pixel column (straight-line fit through the 7 date gridlines)
    days = (pd.to_datetime(X_TICK_DATES) - DATES[0]).days.to_numpy()
    ax, bx = np.polyfit(days, xg, 1)
    # y: the visible horizontal gridlines are the TOP ticks (the 0 line can hide under the data)
    ticks = np.array(Y_TICKS[site][::-1][:len(yg)])                    # top-down values
    ay, by = np.polyfit(ticks, yg, 1)                                 # row = ay * value + by
    return dict(ax=ax, bx=bx, ay=ay, by=by, panel=(r0, r1, c0, c1))


def _orange(img):
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    return (R > 220) & (G > 95) & (G < 175) & (B < 110)


def digitise(path, site, clip=True):
    """Estimated forecast (mm/day) for each day of the test window, read from one panel.
    clip=False keeps negative values (the paper's Figure 4 forecasts dip below 0)."""
    img = np.asarray(Image.open(path).convert("RGB")).astype(int)
    cal = calibrate(img, site)
    orange = _orange(img)
    r0, r1, c0, c1 = cal["panel"]
    # the legend (top-right corner of each panel) has its own orange "x": ignore that corner
    orange[r0:r0 + int(0.17 * (r1 - r0)), c1 - int(0.18 * (c1 - c0)):c1] = False
    arms = [(k * sx, k * sy) for k in (2, 3, 4) for sx in (-1, 1) for sy in (-1, 1)]
    values = []
    for d in range(len(DATES)):
        xc = cal["ax"] * d + cal["bx"]
        best = (-1, None)
        for x in range(int(round(xc)) - 1, int(round(xc)) + 2):
            for y in range(r0 + 5, r1 - 5):
                if not orange[y, x]:
                    continue
                # an "x" marker has four diagonal arms; a plain line has at most two
                score = sum(orange[y + dy, x + dx] for dx, dy in arms)
                if score > best[0]:
                    best = (score, [y])
                elif score == best[0]:
                    best[1].append(y)
        y_centre = np.mean(best[1])
        # At a sharp peak or dip the marker is mostly hidden under the line, so read the tip of
        # the line instead: the day is a peak when the line is lower half a day to either side.
        x = int(round(xc))
        def extent(col):
            ys = np.where(orange[r0:r1, col])[0]
            return (ys.min() + r0, ys.max() + r0) if len(ys) else (None, None)
        (top, bottom), (top_l, bot_l), (top_r, bot_r) = extent(x), extent(x - 4), extent(x + 4)
        if None not in (top, top_l, top_r):
            if top < min(top_l, top_r) - 3:          # peak: tip of the line, minus half its width
                y_centre = top + LINE_HALF_WIDTH
            elif bottom > max(bot_l, bot_r) + 3:     # dip
                y_centre = bottom - LINE_HALF_WIDTH
        values.append((y_centre - cal["by"]) / cal["ay"])
    values = np.clip(values, 0, None) if clip else np.array(values)
    return pd.Series(values, index=DATES, name=site)


def digitise_figure(path, clip=True):
    """All four sites of one figure as a DataFrame (rows = dates, columns = sites)."""
    return pd.concat([digitise(path, s, clip) for s in SITE_PANELS], axis=1)
