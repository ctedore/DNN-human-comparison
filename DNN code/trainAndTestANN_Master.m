tic
clear 

net = vgg19; 
baseName = 'allMorphsvBack_vgg19';
load('lengths.mat');
shuffFreq = 'never';
mixedup = 0;
figTitle = 'vgg19';
numInTrain = 144;
numInVal = 39;
numInTest = 39;
miniBatchSize = 80;
negStim = 'Background';
treatments = {'C'; 'PF'; 'GF'; 'FBdown'; 'FBside'; negStim};
freeze = 1;
if strcmp(figTitle, 'googlenet')
    layersToFreeze = 25; % effectively 5 layers     
    solver = 'adam';
elseif strcmp(figTitle, 'alexnet') 
    layersToFreeze = 7; % effectively 2 layers  
    solver = 'adam';
elseif strcmp(figTitle, 'squeezenet')
    layersToFreeze = 18; % effectively 5 layers      
    solver = 'adam';
elseif strcmp(figTitle, 'resnet18')
    layersToFreeze = 19; % effectively 5 layers      
    solver = 'adam';
elseif strcmp(figTitle, 'vgg16') 
    layersToFreeze = 10; % effectively 4 layers     
    solver = 'sgdm';
elseif strcmp(figTitle, 'vgg19')
    layersToFreeze = 13; % effectively 5 layers     
    solver = 'sgdm';
end
threshAccuracy = 101; % input validation accuracy at which training should stop
numReps = 100;
numImgs = 222;
augm = 0;
scoreThresh = 0.5;
valPat = 3; 
maxEpochs = 10000;
trainOnAll = 1;
numCatsInTrain = 6;
writeCAMs = 0;
dirname = ['CAMs_', baseName];

diaryName = ['diary_', baseName, '.txt'];
diary(diaryName)
 
if augm == 1
    imgSize = [227 227 3];
    augmenter = imageDataAugmenter('RandXReflection',true);
end

numMorphs = length(treatments);
mkdir(dirname);
percentPos = zeros(numReps,numMorphs);

for rep = 1:numReps
    rep
    imds = imageDatastore(treatments{1});
    sortedImgs = natsort(imds.Files);
    [sampImgs,ind] = datasample(sortedImgs, numImgs, 'Replace', false); 
    
    trainset0(:,1) = sampImgs(1:numInTrain);
    trainset_index = ind(1:numInTrain);
       
    valset0(:,1) = sampImgs(numInTrain+1 : numInTrain+numInVal);
    valset_index = ind(numInTrain+1 : numInTrain+numInVal);
    
    testset0(:,1) = sampImgs(numInTrain+numInVal+1 : numImgs);
    testset_index = ind(numInTrain+numInVal+1 : numImgs);
    
    testset_lengths = lengths(testset_index); 

    if trainOnAll == 1
        i = 2;
    else
        i = numMorphs;
    end
    for d = i:numMorphs 
        imds = imageDatastore(treatments{d});
        sortedImgs = natsort(imds.Files);
        trainset0(:,d) = sortedImgs(trainset_index);
        valset0(:,d) = sortedImgs(valset_index);
        testset0(:,d) = sortedImgs(testset_index);
    end
    
    expansFactor = (numCatsInTrain - 1) * 2;
    trainset = cell(numInTrain*expansFactor,1);
    valset = cell(numInVal*expansFactor,1);
    
    for i = 1:numInTrain
        for j = 1:numCatsInTrain-1
            trainset{1+2*(j-1) + (i-1)*expansFactor} = trainset0{i,j};
            trainset{2+2*(j-1) + (i-1)*expansFactor} = trainset0{i,numMorphs};
        end
    end
            
    for i = 1:numInVal
        for j = 1:numCatsInTrain-1
            valset{1+2*(j-1) + (i-1)*expansFactor} = valset0{i,j};
            valset{2+2*(j-1) + (i-1)*expansFactor} = valset0{i,numMorphs};
        end
    end
    
    testset = [];
    for m = 1:numCatsInTrain-1
        testset = vertcat(testset, testset0(:,m));
    end
    testset = vertcat(testset, repmat(testset0(:,numMorphs),numCatsInTrain-1,1));
    
    % labels
    trainLabels = repmat({'Pos'; 'Neg'}, numInTrain*(numCatsInTrain-1),1);
    valLabels = repmat({'Pos'; 'Neg'}, numInVal*(numCatsInTrain-1),1);
    testLabels = vertcat(repmat('Pos', numInTest*(numCatsInTrain-1),1), repmat('Neg', numInTest*(numCatsInTrain-1),1));
    trainLabels = categorical(cellstr(trainLabels));
    valLabels = categorical(cellstr(valLabels));
    testLabels = categorical(cellstr(testLabels));
    
    if mixedup == 1
        trainPerm = randperm(numInTrain*expansFactor);
        valPerm = randperm(numInVal*expansFactor);
        
        trainset = trainset(trainPerm);
        valset = valset(valPerm);
        
        trainLabels = trainLabels(trainPerm);
        valLabels = valLabels(valPerm);
    end
        
    trainStore = imageDatastore(trainset);
    valStore = imageDatastore(valset);
    testStore = imageDatastore(testset);
    
    trainStore.Labels = trainLabels;
    valStore.Labels = valLabels;
    testStore.Labels = testLabels;
    
    if augm == 1
        trainStore = augmentedImageDatastore(imgSize, trainStore, 'DataAugmentation', augmenter);
        valStore = augmentedImageDatastore(imgSize, valStore, 'DataAugmentation', augmenter);
        testStore = augmentedImageDatastore(imgSize, testStore, 'DataAugmentation', augmenter);
    end
    
        
    %% LOAD ANN, MODIFY LAYERS, TRAIN
    numClasses = 2;
    
    if isa(net,'SeriesNetwork') 
      lgraph = layerGraph(net.Layers); 
    else
      lgraph = layerGraph(net);
    end 
    
    [learnableLayer,classLayer] = findLayersToReplace(lgraph);
    
    if isa(learnableLayer,'nnet.cnn.layer.FullyConnectedLayer')
        newLearnableLayer = fullyConnectedLayer(numClasses, ...
            'Name','new_fc', ...
            'WeightLearnRateFactor',10, ...
            'BiasLearnRateFactor',10);

    elseif isa(learnableLayer,'nnet.cnn.layer.Convolution2DLayer')
        newLearnableLayer = convolution2dLayer(1,numClasses, ...
            'Name','new_conv', ...
            'WeightLearnRateFactor',10, ...
            'BiasLearnRateFactor',10);
    end

    lgraph = replaceLayer(lgraph,learnableLayer.Name,newLearnableLayer);
    newClassLayer = classificationLayer('Name','new_classoutput');
    lgraph = replaceLayer(lgraph,classLayer.Name,newClassLayer);
    
    layers = lgraph.Layers;
    connections = lgraph.Connections;

    if freeze == 1
        layers(1:layersToFreeze) = freezeWeights(layers(1:layersToFreeze));
    end
    lgraph = createLgraphUsingConnections(layers,connections);
    
    numIterationsPerEpoch = floor(numel(trainStore.Files)/miniBatchSize);
    
    options = trainingOptions(solver,...
    'Plots','none', ...
    'MiniBatchSize',miniBatchSize,...
    'InitialLearnRate',2e-4,...
    'LearnRateSchedule','piecewise', ...
    'LearnRateDropFactor',0.1, ...
    'LearnRateDropPeriod',10, ...
    'Verbose',true,...
    'ValidationData',valStore,...
    'ValidationFrequency',numIterationsPerEpoch,...
    'L2Regularization', 0.0001,...
    'ValidationPatience', valPat,...
    'ExecutionEnvironment', 'gpu',...
    'OutputFcn',@(info)stopIfAccuracyMeetsThreshold(info,threshAccuracy), ...
    'Shuffle',shuffFreq,... 
    'MaxEpochs',maxEpochs, ...
    'OutputNetwork', 'best-validation-loss');

    tic
    [Mdl,info] = trainNetwork(trainStore,lgraph,options); 
    toc
    [predictedLabels, Scores] = classify(Mdl,testStore);
    
    start = 1;
    Labels = repmat(categorical(cellstr('Pos')), numInTest,1);
    for t = 1:numCatsInTrain
        scores_t = Scores(start:(start+numInTest-1), 2);
        scores(start:start+numInTest-1, rep) = scores_t;
        if t < numCatsInTrain
            sizes(start:start+numInTest-1, rep) = testset_lengths;
        else
            sizes(start:start+numInTest-1, rep) = zeros(numInTest,1);
        end
        fileNames(start:start+numInTest-1, rep) = testStore.Files(start:(start+numInTest-1));
        percentPos(rep,t) = 100 * (size(scores_t(scores_t > scoreThresh), 1) / numInTest);
        start = start + numInTest;
    end
    
    if writeCAMs == 1
        for cam = 1:numInTest*numCatsInTrain
            fname = testStore.Files{cam};
            classActivMap(dirname, figTitle, Mdl, fname, rep, cam);
        end
    end
    
    if trainOnAll == 0
        for t = 2:numMorphs-1
            imds = imageDatastore(treatments{t});
            imds.Files = natsort(imds.Files);
            [predictedLabels, Scores] = classify(Mdl, imds);
            scores_t = Scores(:,2);
            scores(start:start+numImgs-1, rep) = scores_t;
            sizes(start:start+numImgs-1, rep) = lengths;
            fileNames(start:start+numImgs-1, rep) = imds.Files;
            percentPos(rep,t+1) = 100 * (size(scores_t(scores_t > scoreThresh), 1) / numImgs);
            
            if writeCAMs == 1
                for cam = 1:numImgs
                    fname = imds.Files{cam};
                    classActivMap(dirname, figTitle, Mdl, fname, rep, start+cam-1);
                end
            end
            start = start + numImgs;
        end
    end
    percentPos(rep,:)
    
    if rep == 1
        ANNrepNums = start - 1;
    end
    
end

scores = reshape(scores, ANNrepNums*numReps,1);
sizes = reshape(sizes, ANNrepNums*numReps,1);
fileNames = reshape(fileNames, ANNrepNums*numReps,1);

treatmentsForStats = cell(numMorphs,1);
for i = 1:numMorphs
    treatmentsForStats{i} = horzcat(treatments{i}, repmat(' ', [1 10-length(treatments{i})]));
end

ANN = reshape(ones(ANNrepNums, numReps) .* (1:numReps), ANNrepNums*numReps,1);

morphs = [];

if numCatsInTrain == 2
    morphs = repmat(treatmentsForStats{1}, numInTest, 1);
    morphs = vertcat(morphs, repmat(treatmentsForStats{end}, numInTest, 1));
    for i = 2:numMorphs-1
        morphs = vertcat(morphs, repmat(treatmentsForStats{i}, numImgs, 1));
    end
    morphs = repmat(morphs, numReps,1);   
else
    for i = 1:numMorphs
        morphs = vertcat(morphs, repmat(treatmentsForStats{i}, numInTest, 1));
    end
    morphs = repmat(morphs, numReps,1);
end

ANNlabel = zeros(length(scores),1);
for i = 1:length(scores)
    if scores(i) > scoreThresh
        ANNlabel(i) = 1;
    end
end

dataTable = table(morphs, ANN, ANNlabel, scores, sizes, fileNames);
dataTable.morphs = nominal(dataTable.morphs);
dataTable.ANN = nominal(dataTable.ANN);
dataTable.ANNlabel = logical(dataTable.ANNlabel);
dataTable.scores = double(dataTable.scores);
tableName = [baseName, '.txt'];
writetable(dataTable, tableName);

figure
if numCatsInTrain == 2
    treatments = {treatments{1}, treatments{end}, treatments{2:end-1}};
end
percAcc = array2table(percentPos,'VariableNames', treatments);
writetable(percAcc, [baseName, '_overallAcc.txt'])
boxplot(percentPos, 'PlotStyle', 'compact', 'Labels', treatments, 'LabelOrientation', 'inline')
xlim([0.5 numMorphs+0.5])
xticks(1:numMorphs)
ylabel('% Positive Detections')
ylim([0 100])
set(gcf, 'Position', [50 50 250 420])
title(figTitle)
print([baseName, '.jpeg'] , '-r600', '-djpeg')
savefig([baseName, '.fig'])

figure
for rep = 1:numReps
    plot(percentPos(rep,:))
    hold on
end
xlim([0.5 6.5])
xticks(1:6)
xticklabels(treatments) 
ylabel('% Positive Detections')
ylim([0 100])
print([baseName, '_indiv.jpeg'] , '-r600', '-djpeg')
savefig([baseName, '_indiv.fig'])

save([baseName, '_workspace.mat'],'-v7.3')
toc
