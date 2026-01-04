%% BLADE DIGITAL TWIN: Reduced Order Model (POD + Neural Network)
%  1. Generates synthetic "ANSYS" CSV files.
%  2. Trains an AI (Neural Net) on the SVD coefficients.
%  3. Predicts stress for new operating conditions.

clear; clc; close all;

%% SECTION 1: SYNTHETIC DATA GENERATION (Simulating ANSYS Output)
%  We will create 25 training cases (5 Temps x 5 RPMs)
fprintf('--- GENERATING SYNTHETIC ANSYS FILES ---\n');

dataFolder = 'MockANSYSData';
if ~exist(dataFolder, 'dir'), mkdir(dataFolder); end

% Define the "Blade" Geometry (A simple twisted plate)
numNodes = 4000;
x = rand(numNodes, 1) * 5;  % Chord
y = rand(numNodes, 1) * 10; % Span
z = sin(y/3) + (x/10).*y;   % Curvature
NodeIDs = (1:numNodes)';
BaseMesh = [NodeIDs, x, y, z]; % Store mesh for later

% Define Training Grid (Full Factorial)
Temps = linspace(1500, 2000, 5); 
RPMs  = linspace(10000, 16000, 5);
[T_grid, R_grid] = meshgrid(Temps, RPMs);
Train_Inputs = [T_grid(:), R_grid(:)]; % 25 x 2 Matrix
numSamples = size(Train_Inputs, 1);

% Generate and Save CSVs
for i = 1:numSamples
    T = Train_Inputs(i, 1);
    rpm = Train_Inputs(i, 2);
    
    % --- THE PHYSICS ENGINE (Synthetic Stress Formula) ---
    % Stress = Centrifugal (RPM^2 * y) + Thermal (T * Gradient)
    sigma_cent = (rpm/10000)^2 * (y + 1) * 1000; 
    
    % Thermal hotspot near center
    dist_hotspot = sqrt((x-2.5).^2 + (y-5).^2);
    sigma_therm = (T/1000) * exp(-dist_hotspot/3) * 5000;
    
    stress_val = sigma_cent + sigma_therm; % Total Stress (psi)
    
    % Save to CSV format: Node, X, Y, Z, Stress
    filename = sprintf('%s/Blade_T%d_RPM%d.csv', dataFolder, floor(T), floor(rpm));
    header = ["NodeID", "X", "Y", "Z", "Stress_psi"];
    writematrix([BaseMesh, stress_val], filename);
end
fprintf('Generated %d synthetic CSV files in /%s\n', numSamples, dataFolder);


%% SECTION 2: LOAD DATA & DIMENSIONALITY REDUCTION (POD)
fprintf('\n--- LOADING DATA & TRAINING AI ---\n');

% Initialize data containers
% Snapshot Matrix S: Rows = Nodes, Cols = Simulations
S = zeros(numNodes, numSamples); 
Inputs = zeros(numSamples, 2);

files = dir(fullfile(dataFolder, '*.csv'));

% Loop to read files (This mimics reading your real ANSYS data)
for i = 1:length(files)
    fname = fullfile(dataFolder, files(i).name);
    
    % Read file (assuming 5th column is Stress)
    raw = readmatrix(fname); 
    
    % Check: Ensure mesh consistency!
    % (In real life, check if raw(:,1) matches your NodeIDs)
    
    S(:, i) = raw(:, 5); 
    
    % Parse filename to get labels (T, RPM) for training
    % Format: Blade_T1500_RPM10000.csv
    pat = 'T(\d+)_RPM(\d+)';
    tokens = regexp(files(i).name, pat, 'tokens');
    Inputs(i, 1) = str2double(tokens{1}{1}); % Temperature
    Inputs(i, 2) = str2double(tokens{1}{2}); % RPM
end

% 2.1 Perform Singular Value Decomposition (POD)
% S = U * Sigma * V'
[U, Sigma, V] = svd(S, 'econ');

% 2.2 Truncation (Energy Capture)
% We only need the first few modes to capture 99.9% of physics
energy = cumsum(diag(Sigma).^2) / sum(diag(Sigma).^2);
k = find(energy > 0.9999, 1); 
fprintf('Reduced Order Model: Keeping %d modes (captures >99.99%% variance)\n', k);

U_r = U(:, 1:k);        % The spatial "Shapes" of stress
Coeffs = Sigma * V';    % The "Weights" for each training case
Coeffs_r = Coeffs(1:k, :); 


%% SECTION 3: TRAIN NEURAL NETWORK
% Goal: Map [Temp, RPM] -> [POD Coefficients]
% Inputs needs to be Transposed for NN Toolbox (Features x Samples)
X_train = Inputs'; 
Y_train = Coeffs_r;

% Define Network: Small generic Feed-Forward Net
net = fitnet(10); % 10 Hidden Neurons
net.trainParam.showWindow = false; % Hide training GUI
net.trainParam.epochs = 1000;

% Train
net = train(net, X_train, Y_train);


%% SECTION 4: PREDICTION & ENHANCED ANSYS-STYLE VISUALIZATION
% User Query
Query_T = 1545;
Query_RPM = 19288;

fprintf('\n--- PREDICTING: T=%.0f F, RPM=%.0f ---\n', Query_T, Query_RPM);

% A. Predict Coefficients using AI
pred_coeffs = net([Query_T; Query_RPM]);

% B. Reconstruct Full Field (Modes * Coefficients)
Predicted_Stress = U_r * pred_coeffs;

% --- C. ENHANCED PLOTTING ---
figure('Color','w', 'Name', 'AI Stress Prediction', 'NumberTitle', 'off');

% 1. Plot the mesh with stress colors
h = scatter3(BaseMesh(:,2), BaseMesh(:,3), BaseMesh(:,4), 40, Predicted_Stress, 'filled');
axis equal;
view(3); % Switch to 3D using view(3) if preferred
xlabel('X (in)'); ylabel('Y (in)'); zlabel('Z (in)');
title({['ANSYS-Style Stress Prediction']; ...
       sprintf('Condition: %.0f F @ %.0f RPM', Query_T, Query_RPM)}, ...
       'FontSize', 12, 'FontWeight', 'bold');

hold on;

% 2. Find and Mark MAX Stress
[maxS, maxIdx] = max(Predicted_Stress);
maxLoc = BaseMesh(maxIdx, 2:4);
% Plot Red Star marker
plot3(maxLoc(1), maxLoc(2), maxLoc(3), 'p', ...
    'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'k', 'MarkerSize', 15, 'LineWidth', 1.5);
% Add Text Label
text(maxLoc(1), maxLoc(2), maxLoc(3), sprintf('  MAX: %.0f psi', maxS), ...
    'Color', 'r', 'FontWeight', 'bold', 'FontSize', 10, 'VerticalAlignment', 'bottom');

% 3. Find and Mark MIN Stress
[minS, minIdx] = min(Predicted_Stress);
minLoc = BaseMesh(minIdx, 2:4);
% Plot Blue Circle marker
plot3(minLoc(1), minLoc(2), minLoc(3), 'o', ...
    'MarkerFaceColor', 'b', 'MarkerEdgeColor', 'k', 'MarkerSize', 10, 'LineWidth', 1.5);
% Add Text Label
text(minLoc(1), minLoc(2), minLoc(3), sprintf('  MIN: %.0f psi', minS), ...
    'Color', 'b', 'FontWeight', 'bold', 'FontSize', 10, 'VerticalAlignment', 'top');

% 4. ANSYS-Style 9-Band Colorbar
% ANSYS uses 9 distinct color bands. We set the colormap to discretized 'jet'
numBands = 9;
colormap(jet(numBands)); 

% Force the axis limits to exactly min and max stress
cmin = minS;
cmax = maxS;
caxis([cmin cmax]);

% Create the colorbar
cb = colorbar;
ylabel(cb, 'Von Mises Stress (psi)', 'FontSize', 11, 'FontWeight', 'bold');

% 5. Align Ticks with Color Bands
% We need 10 tick marks for 9 bands (start, end, and 8 dividers)
tick_vals = linspace(cmin, cmax, numBands + 1);
cb.Ticks = tick_vals;
cb.TickLabels = arrayfun(@(x) sprintf('%.0f', x), tick_vals, 'UniformOutput', false);

% Optional: Make the background dark grey if you want the "Workbench" look
% set(gca, 'Color', [0.2 0.2 0.2]); 

hold off;