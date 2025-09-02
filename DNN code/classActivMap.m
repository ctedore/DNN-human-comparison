function classActivMap(dirname, netName, Mdl, fname, rep, t)

net = Mdl;
inputSize = net.Layers(1).InputSize(1:2);
classes = net.Layers(end).Classes;
layerName = activationLayerName(netName);
    
im = imread(fname);
imwrite(im, [dirname, '/CAM_ANN', num2str(rep), '_img' num2str(t), '_orig.png'])
imageActivations = activations(net,im,layerName);

scores = squeeze(mean(imageActivations,[1 2]));

if netName ~= "squeezenet"
    fcWeights = net.Layers(end-2).Weights;
    fcBias = net.Layers(end-2).Bias;
    scores =  fcWeights*scores + fcBias;

    weightVector = shiftdim(fcWeights(2,:),-1);
    classActivationMap = sum(imageActivations.*weightVector,3);
else
    classActivationMap = imageActivations(:,:,2);
end

scores = exp(scores)/sum(exp(scores));     

combinedImage = CAMshow(im,classActivationMap);
imwrite(combinedImage, [dirname, '/CAM_ANN', num2str(rep), '_img' num2str(t), '_score', num2str(scores(2)), '.png'])

function combinedImage = CAMshow(im,CAM)
imSize = size(im);
CAM = imresize(CAM,imSize(1:2));
CAM = normalizeImage(CAM);
CAM(CAM<0.2) = 0;
cmap = jet(255).*linspace(0,1,255)';
CAM = ind2rgb(uint8(CAM*255),cmap)*255;

combinedImage = double(rgb2gray(im))/2 + CAM;
combinedImage = normalizeImage(combinedImage)*255;
combinedImage = uint8(combinedImage);
end

function N = normalizeImage(I)
minimum = min(I(:));
maximum = max(I(:));
N = (I-minimum)/(maximum-minimum);
end

function layerName = activationLayerName(netName)

if netName == "squeezenet"
    layerName = 'relu_conv10';
elseif netName == "googlenet"
    layerName = 'inception_5b-output';
elseif netName == "resnet18"
    layerName = 'res5b_relu';
elseif netName == "mobilenetv2"
    layerName = 'out_relu';
end

end
end