// Saves the ROI Manager's circles as a CSV for agglpy
// (col.import_particles, format "imagej"): the columns of
// ROI Manager > More >> > List, but with sub-pixel bounds. List rounds
// them to whole px, which moves every circle by up to 0.5 px.
// Other shapes are saved too; agglpy drops them with a warning.

if (nImages == 0)
    exit("Open the image first.");
n = roiManager("count");
if (n == 0)
    exit("The ROI Manager is empty.");

// folder: the last one used; name: <image>_correction.csv
folder = call("ij.Prefs.get", "agglpy.save_circles.folder", "");
Dialog.create("Save circles for agglpy");
Dialog.addDirectory("Folder", folder);
Dialog.addString("File name", File.getNameWithoutExtension(getTitle()) + "_correction.csv", 40);
Dialog.show();
folder = Dialog.getString();
name = Dialog.getString();
if (!endsWith(folder, "/") && !endsWith(folder, "\\"))
    folder = folder + File.separator;
path = folder + name;
if (!File.isDirectory(folder))
    exit("No folder " + folder);
if (File.exists(path))
    showMessageWithCancel("Save circles", "Replace " + path + "?");

setBatchMode(true);  // no redraw per selected ROI
csv = "Index,Type,X,Y,Width,Height\n";
for (i = 0; i < n; i++) {
    roiManager("select", i);
    type = Roi.getType;
    Roi.getFloatBounds(x, y, w, h);
    csv = csv + i + "," + toUpperCase(substring(type, 0, 1)) + substring(type, 1)
        + "," + d2s(x, 4) + "," + d2s(y, 4) + "," + d2s(w, 4) + "," + d2s(h, 4) + "\n";
}
roiManager("deselect");
run("Select None");
setBatchMode(false);

File.saveString(csv, path);
call("ij.Prefs.set", "agglpy.save_circles.folder", folder);
print(n + " ROIs saved to " + path);
