# DNN-human-comparison
DNN code associated with Arias M, Behrendt L, Dreßler L, Raka A, Perrier C, Elias M, Gomez D, Renoult JP, & Tedore C (2025). Testing the equivalency of human “predators” and deep neural networks in the detection of cryptic moths. Journal of Evolutionary Biology, 38(2), 214–224. https://doi.org/10.5061/dryad.w0vt4b92k 

All code shown here was written by Cynthia Tedore.

Researchers have shown growing interest in using deep neural networks (DNNs) to efficiently test the effects of perceptual processes on the evolution of colour patterns and morphologies. Whether this is a valid approach remains unclear, as it is unknown whether the relative detectability of ecologically relevant stimuli to DNNs actually matches that of biological neural networks. The paper associated with this code compares the performance of 6 DNNs (trained via transfer learning) and humans in detecting differently-camouflaged moths on tree trunks. The code presented here uses transfer learning to train six DNNs (AlexNet, VGG-16, VGG-19, ResNet-18, SqueezeNet, and GoogLeNet) to detect camouflaged artificial moths on tree trunks, and then tests their performance on a previously unseen dataset.

## Description of the data and file structure

1\) Folder entitled "224x224 images," which contains images of moths for DNNs requiring images of this resolution. Each subfolder contains images of a given moth morph. Abbreviations should be interpreted thusly: O=opaque morph, LW=morph with large windows, SW=morph with small windows, BE=morph with large windows touching bottom edges of wings, B3E=morph with large windows touching all three wing edges. Image names are the default names assigned by the camera that took the images.

2\) Folder entitled "227x227 images," which contains images of moths for DNNs requiring images of this resolution. Subfolder and image names are as in (1) above. 

3\) Folder entitled "DNN code," which contains the MATLAB code used to run the DNN simulations. 'trainAndTestANN_Master.m' is the master script used to run the simulations. 'classActivMap.m' is a custom function that is called by the master script. 'lengths.mat' is a file containing the sizes (in pixels) of the moths at their broadest dimension and is read in by the master script. When running the master script, these three files should be located in the directory containing the appropriate-sized image subfolders (i.e. "224x224 images/" or "227x227 images/", described above), and this should also be the working directory in MATLAB.
