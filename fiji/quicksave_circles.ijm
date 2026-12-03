// Quick save of the ROI Manager as a RoiSet .zip (exact circles, colours):
// a backup while correcting. Asks for the folder on the first save of an
// image, then saves there without asking until another image is saved;
// with Alt held it asks again. The previous file becomes <name>.bak.zip.
// To continue later: ROI Manager > More >> > Open... the .zip.
// The result for agglpy is saved with save_circles.ijm (CSV).

if (nImages == 0)
    exit("Open the image first.");
if (roiManager("count") == 0)
    exit("The ROI Manager is empty.");

name = File.getNameWithoutExtension(getTitle());
// IJ prefs keep the last image only (its folder and title, so images of
// the same name in two collections never share a path)
image = getDirectory("image") + getTitle();
path = call("ij.Prefs.get", "agglpy.quicksave.path", "");
last = call("ij.Prefs.get", "agglpy.quicksave.image", "");
// Alt held: ask again (another folder or name); Shift is taken by
// ImageJ (opens the macro in the editor)
if (isKeyDown("alt") || image != last || path == ""
        || !File.isDirectory(File.getDirectory(path))) {
    folder = call("ij.Prefs.get", "agglpy.save_circles.folder", "");
    if (path != "")
        folder = File.getDirectory(path);
    Dialog.create("Quick save for " + name);
    Dialog.addDirectory("Folder", folder);
    Dialog.addString("File name", name + "_correction.zip", 40);
    Dialog.show();
    folder = Dialog.getString();
    file = Dialog.getString();
    if (!endsWith(folder, "/") && !endsWith(folder, "\\"))
        folder = folder + File.separator;
    if (!File.isDirectory(folder))
        exit("No folder " + folder);
    path = folder + file;
    call("ij.Prefs.set", "agglpy.quicksave.image", image);
    call("ij.Prefs.set", "agglpy.quicksave.path", path);
}

// the backup ends in .zip too: ImageJ opens a RoiSet only by that ending
backup = substring(path, 0, lengthOf(path) - 4) + ".bak.zip";
if (File.exists(path)) {
    if (File.exists(backup))
        deleted = File.delete(backup);
    renamed = File.rename(path, backup);
}
roiManager("deselect");
roiManager("save", path);
showStatus(roiManager("count") + " ROIs saved to " + path);
