%%Thomas Walker AI Image Detection 
%%Final Project 
%% 1. Set and verify the dataset path
dataFolder = '%%leave personal dataset path out of public githib';

trainFolder = fullfile(dataFolder, 'train');
testFolder  = fullfile(dataFolder, 'test');

assert(isfolder(trainFolder), 'Training folder not found.');
assert(isfolder(testFolder), 'Test folder not found.');


%% 2. Create image datastores
% Labels come from the REAL and FAKE subfolder names.
imdsTrain = imageDatastore(trainFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

imdsTest = imageDatastore(testFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');


%% 3. Check class counts
disp('Training images by class:')
countEachLabel(imdsTrain)

disp('Test images by class:')
countEachLabel(imdsTest)
%% 4. Select balanced training, validation, and test subsets
rng(42);  % Reproducible random selection

[imdsTrainSmall, imdsRemaining] = splitEachLabel( ...
    imdsTrain, 4000, 'randomized');

imdsValidation = splitEachLabel( ...
    imdsRemaining, 1000, 'randomized');

imdsTestSmall = splitEachLabel( ...
    imdsTest, 1000, 'randomized');

disp('Training subset:')
countEachLabel(imdsTrainSmall)

disp('Validation subset:')
countEachLabel(imdsValidation)

disp('Test subset:')
countEachLabel(imdsTestSmall)

%% 5. Check subset dimensions and generate fingerprints
datasets = {imdsTrainSmall, imdsValidation, imdsTestSmall};
subsetNames = {'Training', 'Validation', 'Test'};

subsetDimensions = cell(1, 3);
subsetHashes = cell(1, 3);
hasher = java.security.MessageDigest.getInstance('SHA-256');

for d = 1:3
    currentData = datasets{d};
    numImages = numel(currentData.Files);

    dimensions = zeros(numImages, 3);
    hashes = strings(numImages, 1);

    for i = 1:numImages
        img = readimage(currentData, i);

        dimensions(i, :) = ...
            [size(img, 1), size(img, 2), size(img, 3)];

        % Include dimensions and pixel values in the fingerprint.
        hasher.reset();
        hasher.update(typecast(uint32(dimensions(i, :)), 'int8'));
        hasher.update(typecast(img(:), 'int8'));
        digest = typecast(hasher.digest(), 'uint8');
        hashes(i) = string(reshape(dec2hex(digest, 2).', 1, []));

        if mod(i, 1000) == 0
            fprintf('%s: %d / %d checked\n', ...
                subsetNames{d}, i, numImages);
        end
    end

    subsetDimensions{d} = dimensions;
    subsetHashes{d} = hashes;

    fprintf('\n%s dimensions [height width channels]:\n', subsetNames{d});
    disp(unique(dimensions, 'rows'))

    unexpected = any(dimensions ~= [32 32 3], 2);
    fprintf('Unexpected dimensions: %d\n\n', sum(unexpected));
end

%% 6. Report duplicates within and across subsets
for d = 1:3
    hashes = subsetHashes{d};
    repeated = numel(hashes) - numel(unique(hashes));

    fprintf('%s repeated copies: %d\n', subsetNames{d}, repeated);
end

% Count distinct fingerprints shared between each pair.
pairs = [1 2; 1 3; 2 3];

for p = 1:size(pairs, 1)
    a = pairs(p, 1);
    b = pairs(p, 2);

    shared = intersect(subsetHashes{a}, subsetHashes{b});

    fprintf('%s–%s shared images: %d\n', ...
        subsetNames{a}, subsetNames{b}, numel(shared));
end

%% 7. Check duplicate images for conflicting labels
allHashes = vertcat(subsetHashes{:});
allLabels = [imdsTrainSmall.Labels; ...
             imdsValidation.Labels; ...
             imdsTestSmall.Labels];

[~, ~, group] = unique(allHashes);

labelCounts = accumarray(group, double(allLabels == 'REAL'), [], @sum);
groupCounts = accumarray(group, 1);

conflictingGroups = (labelCounts > 0) & (labelCounts < groupCounts);

fprintf('Pixel fingerprints with conflicting labels: %d\n', ...
    sum(conflictingGroups));

%% 8. Remove duplicates from the selected subsets
trainHashes = subsetHashes{1};
valHashes   = subsetHashes{2};
testHashes  = subsetHashes{3};

% Keep validation images only if they are absent from test.
keepVal = ~ismember(valHashes, testHashes);

% Keep the first occurrence of each training fingerprint.
[~, firstTrain] = unique(trainHashes, 'stable');
keepTrain = false(numel(trainHashes), 1);
keepTrain(firstTrain) = true;

% Exclude training images appearing in validation or test.
keepTrain = keepTrain ...
    & ~ismember(trainHashes, valHashes) ...
    & ~ismember(trainHashes, testHashes);

% Create cleaned datastores.
imdsTrainClean = subset(imdsTrainSmall, find(keepTrain));
imdsValidationClean = subset(imdsValidation, find(keepVal));
imdsTestClean = imdsTestSmall;

% Keep matching fingerprints for verification.
trainHashesClean = trainHashes(keepTrain);
valHashesClean   = valHashes(keepVal);
testHashesClean  = testHashes;

fprintf('Training entries removed: %d\n', sum(~keepTrain));
fprintf('Validation entries removed: %d\n', sum(~keepVal));

disp('Cleaned training counts:')
countEachLabel(imdsTrainClean)

disp('Cleaned validation counts:')
countEachLabel(imdsValidationClean)

disp('Test counts:')
countEachLabel(imdsTestClean)
%% 9. Verify duplicate removal
cleanHashes = {trainHashesClean, valHashesClean, testHashesClean};

for d = 1:3
    assert(numel(unique(cleanHashes{d})) == numel(cleanHashes{d}), ...
        'Duplicates remain within a subset.');
end

assert(isempty(intersect(trainHashesClean, valHashesClean)), ...
    'Training-validation overlap remains.');
assert(isempty(intersect(trainHashesClean, testHashesClean)), ...
    'Training-test overlap remains.');
assert(isempty(intersect(valHashesClean, testHashesClean)), ...
    'Validation-test overlap remains.');

disp('Passed: no exact duplicates within or across cleaned subsets.')

%% 10. Extract color and contrast features
datasets = {imdsTrainClean, imdsValidationClean};
featureMatrices = cell(1, 2);

featureNames = {'MeanR', 'MeanG', 'MeanB', ...
                'StdR', 'StdG', 'StdB', 'StdGray'};

for d = 1:2
    currentData = datasets{d};
    features = zeros(numel(currentData.Files), 7);

    for i = 1:numel(currentData.Files)
        % Convert uint8 pixel values to doubles in [0, 1].
        img = im2double(readimage(currentData, i));

        % One column per color channel.
        pixels = reshape(img, [], 3);
        gray = rgb2gray(img);

        features(i, :) = [mean(pixels, 1), ...
                          std(pixels, 0, 1), ...
                          std(gray(:))];
    end

    featureMatrices{d} = features;
end

XTrain = featureMatrices{1};
XValidation = featureMatrices{2};

YTrain = imdsTrainClean.Labels;
YValidation = imdsValidationClean.Labels;

disp('Example training features:')
disp(array2table(XTrain(1:5, :), 'VariableNames', featureNames))


%% 11. Standardize using training statistics only
featureMean = mean(XTrain, 1);
featureStd = std(XTrain, 0, 1);

% Avoid division by zero if a feature is constant.
featureStd(featureStd == 0) = 1;

XTrainScaled = (XTrain - featureMean) ./ featureStd;
XValidationScaled = (XValidation - featureMean) ./ featureStd;


%% 12. Fit logistic regression and select regularization
% Larger lambda means a stronger penalty on model coefficients.
lambdaValues = [0.0001; 0.001; 0.01; 0.1; 1];
validationAccuracy = zeros(numel(lambdaValues), 1);
candidateModels = cell(numel(lambdaValues), 1);

for k = 1:numel(lambdaValues)
    candidateModels{k} = fitclinear(XTrainScaled, YTrain, ...
        'Learner', 'logistic', ...
        'Regularization', 'ridge', ...
        'Lambda', lambdaValues(k), ...
        'Solver', 'lbfgs');

    predictions = predict(candidateModels{k}, XValidationScaled);

    validationAccuracy(k) = mean(predictions == YValidation);
end

disp(table(lambdaValues, validationAccuracy, ...
    'VariableNames', {'Lambda', 'ValidationAccuracy'}))

[bestValidationAccuracy, bestIndex] = max(validationAccuracy);
logisticModel = candidateModels{bestIndex};
bestLambda = lambdaValues(bestIndex);

fprintf('Selected lambda: %.4g\n', bestLambda);
fprintf('Selected validation accuracy: %.2f%%\n', ...
    100 * bestValidationAccuracy);

%% 13. Define a small CNN
rng(42);

layers = [
    imageInputLayer([32 32 3], 'Normalization', 'none')

    convolution2dLayer(3, 16, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)

    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer

    globalAveragePooling2dLayer
    fullyConnectedLayer(2)
    softmaxLayer
];

analyzeNetwork(layers)

%% 14. Prepare CNN image arrays
cnnDatastores = {imdsTrainClean, imdsValidationClean};
cnnImages = cell(1, 2);

for d = 1:2
    currentData = cnnDatastores{d};
    numImages = numel(currentData.Files);

    images = zeros(32, 32, 3, numImages, 'single');

    for i = 1:numImages
        images(:, :, :, i) = im2single(readimage(currentData, i));
    end

    cnnImages{d} = images;
end

XTrainCNN = cnnImages{1};
XValidationCNN = cnnImages{2};

YTrainCNN = imdsTrainClean.Labels;
YValidationCNN = imdsValidationClean.Labels;

clear cnnImages images

disp('CNN training array size:')
disp(size(XTrainCNN))

%% 15. Configure CNN training
miniBatchSize = 64;
iterationsPerEpoch = ceil(numel(YTrainCNN) / miniBatchSize);

options = trainingOptions('adam', ...
    'InitialLearnRate', 0.001, ...
    'MaxEpochs', 10, ...
    'MiniBatchSize', miniBatchSize, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XValidationCNN, YValidationCNN}, ...
    'ValidationFrequency', iterationsPerEpoch, ...
    'OutputNetwork', 'best-validation-loss', ...
    'Metrics', 'accuracy', ...
    'ExecutionEnvironment', 'auto', ...
    'Plots', 'training-progress', ...
    'Verbose', true);


%% 16. Train CNN using cross-entropy loss
rng(42);

[cnnModel, cnnTrainingInfo] = trainnet( ...
    XTrainCNN, YTrainCNN, layers, 'crossentropy', options);

%% 17. Verify JPEG compression on one validation image
original = readimage(imdsValidationClean, 1);
jpegQuality = 50;

% Encode to a temporary JPEG, then decode it.
temporaryFile = [tempname, '.jpg'];
imwrite(original, temporaryFile, 'jpg', 'Quality', jpegQuality);
compressed = imread(temporaryFile);
delete(temporaryFile);

% Verify that compression preserves image dimensions.
assert(isequal(size(original), size(compressed)), ...
    'Image dimensions changed.');

figure;
imshowpair(original, compressed, 'montage');
title(sprintf('Original (left) | JPEG quality %d (right)', jpegQuality));

% Measure the pixel changes.
pixelDifference = abs(im2double(original) - im2double(compressed));
fprintf('Mean absolute pixel change: %.6f\n', ...
    mean(pixelDifference(:)));

%% 18. Verify predictions on the example pair
exampleImages = {original, compressed};
exampleFeatures = zeros(2, 7);
exampleCNN = zeros(32, 32, 3, 2, 'single');

for i = 1:2
    img = im2double(exampleImages{i});
    pixels = reshape(img, [], 3);
    gray = rgb2gray(img);

    exampleFeatures(i, :) = [mean(pixels, 1), ...
                             std(pixels, 0, 1), ...
                             std(gray(:))];

    exampleCNN(:, :, :, i) = im2single(exampleImages{i});
end

% Apply the existing training statistics.
exampleScaled = (exampleFeatures - featureMean) ./ featureStd;
logisticPredictions = predict(logisticModel, exampleScaled);

% Match CNN output columns to the training category order.
cnnScores = minibatchpredict(cnnModel, exampleCNN);
cnnPredictions = scores2label(cnnScores, categories(YTrainCNN));

condition = ["Original"; "JPEG quality 50"];
trueLabel = repmat(imdsValidationClean.Labels(1), 2, 1);

disp(table(condition, trueLabel, logisticPredictions, cnnPredictions))

%% 19. Collect test predictions under each compression condition
conditionNames = ["Original"; "JPEG 90"; "JPEG 70"; ...
                  "JPEG 50"; "JPEG 30"];
qualityValues = [NaN, 90, 70, 50, 30];

YTest = imdsTestClean.Labels;
numTest = numel(YTest);

logisticTestPredictions = cell(5, 1);
cnnTestPredictions = cell(5, 1);

temporaryFile = [tempname, '.jpg'];

for c = 1:numel(conditionNames)
    testFeatures = zeros(numTest, 7);
    testImagesCNN = zeros(32, 32, 3, numTest, 'single');

    for i = 1:numTest
        % Always start from the original file.
        img = readimage(imdsTestClean, i);

        if c > 1
            imwrite(img, temporaryFile, 'jpg', ...
                'Quality', qualityValues(c));
            img = imread(temporaryFile);
        end

        % Both models receive the same decoded image.
        imgDouble = im2double(img);
        pixels = reshape(imgDouble, [], 3);
        gray = rgb2gray(imgDouble);

        testFeatures(i, :) = [mean(pixels, 1), ...
                              std(pixels, 0, 1), ...
                              std(gray(:))];

        testImagesCNN(:, :, :, i) = im2single(img);

        if mod(i, 500) == 0
            fprintf('%s: %d / %d prepared\n', ...
                char(conditionNames(c)), i, numTest);
        end
    end

    % Reuse training-set scaling; do not fit anything on test data.
    testFeaturesScaled = ...
        (testFeatures - featureMean) ./ featureStd;

    logisticTestPredictions{c} = ...
        predict(logisticModel, testFeaturesScaled);

    scores = minibatchpredict(cnnModel, testImagesCNN);
    cnnTestPredictions{c} = ...
        scores2label(scores, categories(YTrainCNN));

    fprintf('%s predictions complete.\n', char(conditionNames(c)));
end

if isfile(temporaryFile)
    delete(temporaryFile);
end

%% 20. Calculate test metrics for both models
modelNames = ["Logistic regression"; "CNN"];
predictionSets = {logisticTestPredictions, cnnTestPredictions};

numConditions = numel(conditionNames);
numRows = 2 * numConditions;

Model = strings(numRows, 1);
Condition = strings(numRows, 1);
Accuracy = zeros(numRows, 1);
Precision = NaN(numRows, 1);
Recall = NaN(numRows, 1);
F1 = NaN(numRows, 1);
TP = zeros(numRows, 1);
FP = zeros(numRows, 1);
TN = zeros(numRows, 1);
FN = zeros(numRows, 1);

actualFake = (YTest == 'FAKE');

for m = 1:2
    predictions = predictionSets{m};

    for c = 1:numConditions
        row = (m - 1) * numConditions + c;
        predictedFake = (predictions{c} == 'FAKE');

        TP(row) = sum(actualFake & predictedFake);
        FP(row) = sum(~actualFake & predictedFake);
        TN(row) = sum(~actualFake & ~predictedFake);
        FN(row) = sum(actualFake & ~predictedFake);

        Model(row) = modelNames(m);
        Condition(row) = conditionNames(c);

        Accuracy(row) = (TP(row) + TN(row)) / numel(YTest);

        if TP(row) + FP(row) > 0
            Precision(row) = TP(row) / (TP(row) + FP(row));
        end

        if TP(row) + FN(row) > 0
            Recall(row) = TP(row) / (TP(row) + FN(row));
        end

        if 2*TP(row) + FP(row) + FN(row) > 0
            F1(row) = 2*TP(row) / ...
                (2*TP(row) + FP(row) + FN(row));
        end

        assert(TP(row) + FP(row) + TN(row) + FN(row) == numel(YTest), ...
            'Confusion counts do not match the test-set size.');
    end
end

testResults = table(Model, Condition, Accuracy, Precision, ...
                    Recall, F1, TP, FP, TN, FN);

disp(testResults)

%% 21. Create a presentation results table
resultsSummary = testResults(:, ...
    {'Model', 'Condition', 'Accuracy', 'Precision', 'Recall', 'F1'});

% Convert metric fractions to percentages.
metricNames = {'Accuracy', 'Precision', 'Recall', 'F1'};

for k = 1:numel(metricNames)
    name = metricNames{k};
    resultsSummary.(name) = 100 * resultsSummary.(name);
end

% Accuracy change relative to each model's original-image result.
resultsSummary.AccuracyChange_pp = zeros(height(resultsSummary), 1);

modelNames = ["Logistic regression"; "CNN"];

for m = 1:numel(modelNames)
    rows = resultsSummary.Model == modelNames(m);
    originalRow = rows & resultsSummary.Condition == "Original";
    originalAccuracy = resultsSummary.Accuracy(originalRow);

    resultsSummary.AccuracyChange_pp(rows) = ...
        resultsSummary.Accuracy(rows) - originalAccuracy;
end

% Round only the display/export table; preserve testResults.
for k = 1:numel(metricNames)
    name = metricNames{k};
    resultsSummary.(name) = round(resultsSummary.(name), 2);
end

resultsSummary.AccuracyChange_pp = ...
    round(resultsSummary.AccuracyChange_pp, 2);

disp('Metrics are percentages; accuracy changes are percentage points.')
disp(resultsSummary)

writetable(resultsSummary, 'test_results_summary.csv');


%% 22. Plot accuracy, precision-recall, and F1
logisticRows = testResults.Model == "Logistic regression";
cnnRows = testResults.Model == "CNN";
x = 1:numel(conditionNames);

performanceFigure = figure('Position', [80 100 1500 520]);
layout = tiledlayout(1, 3, 'TileSpacing', 'compact', ...
    'Padding', 'compact');

% Panel 1: accuracy comparison.
nexttile;
plot(x, 100 * testResults.Accuracy(logisticRows), ...
    '-o', 'LineWidth', 2);
hold on;
plot(x, 100 * testResults.Accuracy(cnnRows), ...
    '-s', 'LineWidth', 2);
yline(50, '--', '50% reference', 'HandleVisibility', 'off');
hold off;
title('Test accuracy');
ylabel('Accuracy (%)');
legend('Logistic regression', 'CNN', 'Location', 'southwest');

% Panel 2: CNN precision and recall.
nexttile;
plot(x, 100 * testResults.Precision(cnnRows), ...
    '-o', 'LineWidth', 2);
hold on;
plot(x, 100 * testResults.Recall(cnnRows), ...
    '-s', 'LineWidth', 2);
hold off;
title('CNN precision and recall');
ylabel('Metric (%)');
legend('Precision', 'Recall', 'Location', 'southwest');

% Panel 3: F1 comparison.
nexttile;
plot(x, 100 * testResults.F1(logisticRows), ...
    '-o', 'LineWidth', 2);
hold on;
plot(x, 100 * testResults.F1(cnnRows), ...
    '-s', 'LineWidth', 2);
hold off;
title('FAKE-class F1 score');
ylabel('F1 (%)');
legend('Logistic regression', 'CNN', 'Location', 'southwest');

% Apply consistent formatting to all panels.
axesHandles = findall(performanceFigure, 'Type', 'axes');

for k = 1:numel(axesHandles)
    ax = axesHandles(k);
    ax.XTick = x;
    ax.XTickLabel = cellstr(conditionNames);
    ax.XTickLabelRotation = 30;
    ax.XLim = [0.8, numel(conditionNames) + 0.2];
    ax.YLim = [0 100];
    ax.FontSize = 12;
    grid(ax, 'on');
    xlabel(ax, 'Image condition');
end

title(layout, ...
    'JPEG robustness: same 2,000 test images; FAKE is positive');

exportgraphics(performanceFigure, ...
    'jpeg_performance.png', 'Resolution', 300);
exportgraphics(performanceFigure, ...
    'jpeg_performance.pdf', 'ContentType', 'vector');


%% 23. Plot selected CNN confusion matrices
selectedConditions = ["Original", "JPEG 50", "JPEG 30"];
classNames = {'REAL', 'FAKE'};

confusionFigure = figure('Position', [80 100 1400 480]);
layout = tiledlayout(1, 3, 'TileSpacing', 'compact', ...
    'Padding', 'compact');

for k = 1:numel(selectedConditions)
    row = find(cnnRows & ...
        testResults.Condition == selectedConditions(k));

    % Rows = actual class; columns = predicted class.
    % Class order: REAL, FAKE.
    counts = [testResults.TN(row), testResults.FP(row); ...
              testResults.FN(row), testResults.TP(row)];

    ax = nexttile;
    imagesc(ax, counts);
    clim(ax, [0 1000]);
    axis(ax, 'square');
    colorbar(ax);

    xticks(ax, 1:2);
    yticks(ax, 1:2);
    xticklabels(ax, classNames);
    yticklabels(ax, classNames);
    xlabel(ax, 'Predicted class');
    ylabel(ax, 'Actual class');
    title(ax, selectedConditions(k));
    ax.FontSize = 12;

    % Print the image count inside each cell.
    for r = 1:2
        for c = 1:2
            text(ax, c, r, sprintf('%d', counts(r, c)), ...
                'HorizontalAlignment', 'center', ...
                'FontWeight', 'bold', 'FontSize', 16, ...
                'Color', 'white', 'BackgroundColor', 'black');
        end
    end
end

colormap(confusionFigure, parula);
title(layout, 'CNN error patterns — counts, shared color scale');

exportgraphics(confusionFigure, ...
    'cnn_confusion_matrices.png', 'Resolution', 300);
exportgraphics(confusionFigure, ...
    'cnn_confusion_matrices.pdf', 'ContentType', 'vector');

%% 24. Show REAL images that flip to FAKE after JPEG 50
originalIndex = find(conditionNames == "Original");
compressedIndex = find(conditionNames == "JPEG 50");

originalPredictions = cnnTestPredictions{originalIndex};
compressedPredictions = cnnTestPredictions{compressedIndex};

% Correct originally, then incorrectly flagged as FAKE.
flipped = (YTest == 'REAL') ...
    & (originalPredictions == 'REAL') ...
    & (compressedPredictions == 'FAKE');

exampleIndices = find(flipped);
fprintf('REAL -> FAKE flips at JPEG 50: %d\n', numel(exampleIndices));

numExamples = min(3, numel(exampleIndices));

if numExamples > 0
    exampleFigure = figure('Position', [100 100 850 850]);
    layout = tiledlayout(numExamples, 2, ...
        'TileSpacing', 'compact', 'Padding', 'compact');

    temporaryFile = [tempname, '.jpg'];

    for k = 1:numExamples
        imageIndex = exampleIndices(k);
        original = readimage(imdsTestClean, imageIndex);

        imwrite(original, temporaryFile, 'jpg', 'Quality', 50);
        compressed = imread(temporaryFile);

        nexttile;
        imshow(original, 'InitialMagnification', 'fit');
        title(sprintf('Test image %d: original\nTrue: REAL | CNN: REAL', ...
            imageIndex));

        nexttile;
        imshow(compressed, 'InitialMagnification', 'fit');
        title('JPEG 50: same image | True: REAL | CNN: FAKE');
    end

    delete(temporaryFile);

    title(layout, ...
        'Correct original predictions that become false positives');

    exportgraphics(exampleFigure, ...
        'cnn_real_to_fake_examples.png', 'Resolution', 300);
end