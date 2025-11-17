% Load the dataset
[file, path] = uigetfile('*.csv', 'Select the dataset file');
if isequal(file, 0)
    error('No file selected.');
else
    data = readtable(fullfile(path, file));
end

% Display dataset summary
disp('Dataset Summary:');
disp(summary(data));

% Plot correlation heatmap for numerical features
figure;
corrMatrix = corr(table2array(data(:, 1:end-1)));
heatmap(corrMatrix, 'Title', 'Feature Correlation Heatmap', ...
    'XLabel', 'Features', 'YLabel', 'Features');

% Extract features (X) and target variable (y)
X = table2array(data(:, 1:end-1)); % Assuming the last column is the target
y = table2array(data(:, end));     % Target variable

% Check for missing values and handle them
if any(ismissing(data), 'all')
    disp('Missing values detected. Filling with column means...');
    data = fillmissing(data, 'constant', mean(table2array(data), 'omitnan'));
end

% Normalize the feature data (like StandardScaler in Python)
X = normalize(X);

% Visualize feature distributions
figure;
for i = 1:size(X, 2)
    subplot(ceil(sqrt(size(X, 2))), ceil(sqrt(size(X, 2))), i);
    histogram(X(:, i));
    title(['Feature ', num2str(i)]);
end

% Split data into training and testing sets (70-30 split)
cv = cvpartition(size(X, 1), 'HoldOut', 0.3);
X_train = X(training(cv), :);
y_train = y(training(cv), :);
X_test = X(test(cv), :);
y_test = y(test(cv), :);

% Perform feature selection using ANOVA F-test
[idx, scores] = fscchi2(X_train, y_train);
disp('Feature Importance Scores:');
disp(scores);
disp('Selected Features:');
disp(find(idx));

% Train a Decision Tree classifier
model = fitctree(X_train, y_train);

% Visualize the decision tree
view(model, 'Mode', 'graph');

% Perform cross-validation
cv_model = crossval(model, 'KFold', 5);
cv_loss = kfoldLoss(cv_model);
disp(['Cross-Validation Loss: ', num2str(cv_loss)]);

% Predict on the test set
y_pred = predict(model, X_test);

% Calculate evaluation metrics
accuracy = sum(y_pred == y_test) / length(y_test);
disp(['Accuracy: ', num2str(accuracy)]);

precision = sum((y_pred == 1) & (y_test == 1)) / sum(y_pred == 1);
recall = sum((y_pred == 1) & (y_test == 1)) / sum(y_test == 1);
f1_score = 2 * (precision * recall) / (precision + recall);

disp(['Precision: ', num2str(precision)]);
disp(['Recall: ', num2str(recall)]);
disp(['F1 Score: ', num2str(f1_score)]);

% Confusion matrix
confMat = confusionmat(y_test, y_pred);
disp('Confusion Matrix:');
disp(confMat);

% Plot the confusion matrix heatmap
figure;
heatmap(confMat, 'Title', 'Confusion Matrix', ...
    'XLabel', 'Predicted', 'YLabel', 'Actual');

% Hyperparameter tuning example for a Decision Tree
model_optimized = fitctree(X_train, y_train, ...
    'OptimizeHyperparameters', 'all', ...
    'HyperparameterOptimizationOptions', ...
    struct('AcquisitionFunctionName', 'expected-improvement-plus'));

% Predict with the optimized model
y_pred_optimized = predict(model_optimized, X_test);

% Calculate accuracy for the optimized model
accuracy_optimized = sum(y_pred_optimized == y_test) / length(y_test);
disp(['Optimized Accuracy: ', num2str(accuracy_optimized)]);

% Visualize the optimized tree
view(model_optimized, 'Mode', 'graph');

% Compare results of original and optimized models
disp('Comparison of Model Metrics:');
disp(['Original Accuracy: ', num2str(accuracy)]);
disp(['Optimized Accuracy: ', num2str(accuracy_optimized)]);
disp(['Cross-Validation Loss (Original): ', num2str(cv_loss)]);
