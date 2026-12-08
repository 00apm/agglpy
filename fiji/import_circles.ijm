// Draws the circles of a CSV on the active image and moves them into the
// ROI Manager for correction. Reads an agglpy particle CSV (columns id, x,
// y, r in px) or the CSV of save_circles.ijm (Index, Type, X, Y, Width,
// Height: bounding boxes in ImageJ's coordinates), so a saved correction
// can be corrected again.
//
// Coordinates: agglpy puts pixel centres at whole numbers, ImageJ puts
// pixel corners there, so every centre moves by +0.5 px (agglpy's ImageJ
// reader takes the 0.5 px off again). Sizes are not rounded.
// The scale is removed in memory so ImageJ measures in px: don't save the
// image.
// Largest circles first: ImageJ selects the last ROI under a click, so
// small circles stay on top and clickable.
//
// After correcting: save_circles.ijm (not ROI Manager > List: it rounds
// the circles to whole px).

if (nImages == 0)
    exit("Open the image first.");
if (roiManager("count") > 0)
    exit("The ROI Manager is not empty: save or reset it first.");
image = getImageID();
path = File.openDialog("Circles for " + getTitle());

// a table of its own (named after the file): the Results table stays as it is
Table.open(path);
table = Table.title;
columns = "," + replace(Table.headings(table), "\t", ",") + ",";
n = Table.size(table);
if (indexOf(columns, ",x,") >= 0 && indexOf(columns, ",y,") >= 0
        && indexOf(columns, ",r,") >= 0) {
    xs = Table.getColumn("x", table);
    ys = Table.getColumn("y", table);
    rs = Table.getColumn("r", table);
} else if (indexOf(columns, ",X,") >= 0 && indexOf(columns, ",Y,") >= 0
        && indexOf(columns, ",Width,") >= 0 && indexOf(columns, ",Height,") >= 0) {
    // bounding boxes: centres moved to agglpy's coordinates (the drawing
    // below moves them back); ovals only, each as a circle of its mean
    // diameter, other shapes left out
    typed = indexOf(columns, ",Type,") >= 0;
    xs = newArray(n);
    ys = newArray(n);
    rs = newArray(n);
    m = 0;
    for (i = 0; i < n; i++) {
        if (!typed || Table.getString("Type", i, table) == "Oval") {
            w = Table.get("Width", i, table);
            h = Table.get("Height", i, table);
            xs[m] = Table.get("X", i, table) + w / 2 - 0.5;
            ys[m] = Table.get("Y", i, table) + h / 2 - 0.5;
            rs[m] = (w + h) / 4;
            m++;
        }
    }
    if (m < n)
        print((n - m) + " shapes other than ovals left out");
    xs = Array.trim(xs, m);
    ys = Array.trim(ys, m);
    rs = Array.trim(rs, m);
    n = m;
} else
    exit("No columns x, y, r or X, Y, Width, Height in " + path);
close(table);

// optional undo keys keep deleted circles in this temp folder: they
// belong to the previous image
undo = getDirectory("temp") + "agglpy_undo" + File.separator;
if (File.isDirectory(undo)) {
    files = getFileList(undo);
    for (i = 0; i < files.length; i++)
        deleted = File.delete(undo + files[i]);
}

selectImage(image);
run("Set Scale...", "distance=0 known=0 unit=pixel");
Overlay.remove;
order = Array.rankPositions(rs);  // smallest first
for (k = n - 1; k >= 0; k--) {
    i = order[k];
    x = xs[i] + 0.5;
    y = ys[i] + 0.5;
    makeOval(x - rs[i], y - rs[i], 2 * rs[i], 2 * rs[i]);
    Overlay.addSelection("yellow");
}
run("Select None");
run("To ROI Manager");
print(n + " circles from " + path);
