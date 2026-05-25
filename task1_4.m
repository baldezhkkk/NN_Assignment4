% 1. Генерація даних
clusters_2d = 6;
points_per_cluster_2d = 8;
std_dev_2d = 0.4;
centers_2d = [2 2; 2 8; 5 5; 8 2; 8 8; 5 2]'; 

X_2d = [];
for i = 1:clusters_2d
    cluster_pts = centers_2d(:, i) + std_dev_2d * randn(2, points_per_cluster_2d);
    X_2d = [X_2d, cluster_pts];
end

figure('Name', 'Завдання 1: Вхідні 2D дані');
plot(X_2d(1,:), X_2d(2,:), 'k.', 'MarkerSize', 12);
title('Розподіл вхідних двовимірних даних');
grid on; axis equal;

% 2 & 3. Формування та навчання competlayer
net_comp = competlayer(clusters_2d);
net_comp = configure(net_comp, X_2d);

maxEpochs = 250;  
step = 5;        
n_steps = maxEpochs / step; 

figure('Name', 'Завдання 3: Процес навчання');
hold on;
plot(X_2d(1,:), X_2d(2,:), 'k.', 'MarkerSize', 10, 'DisplayName', 'Дані');

colors = lines(n_steps);

for k = 1:n_steps
    net_comp.trainParam.epochs = step;
    net_comp = train(net_comp, X_2d);
    W = net_comp.IW{1};
    
    % Малюємо позиції нейронів. Додаємо в легенду лише першу та останню епохи.
    if k == 1 || k == n_steps
        plot(W(:,1), W(:,2), 'o', 'MarkerSize', 8, 'LineWidth', 2, ...
             'MarkerEdgeColor', colors(k,:), 'MarkerFaceColor', 'w', ...
             'DisplayName', ['Епоха: ', num2str(k * step)]);
    else
        plot(W(:,1), W(:,2), 'o', 'MarkerSize', 8, 'LineWidth', 2, ...
             'MarkerEdgeColor', colors(k,:), 'MarkerFaceColor', 'w', ...
             'HandleVisibility', 'off');
    end
end
title('Динаміка навчання нейронів (250 епох)');
legend('show', 'Location', 'bestoutside');
grid on; axis equal; hold off;

% 4. Тестування
X_test = [3 3; 7 7; 5 1; 2 9]'; 
cluster_indices = vec2ind(net_comp(X_test));

disp('--- Результати тестування ---');
disp('Індекси кластерів для тестових точок:'); 
disp(cluster_indices);

figure('Name', 'Завдання 4: Тестування');
hold on;
plot(X_2d(1,:), X_2d(2,:), 'k.', 'MarkerSize', 10, 'DisplayName', 'Навчальні дані');
plot(W(:,1), W(:,2), 'bs', 'MarkerSize', 12, 'LineWidth', 2, 'DisplayName', 'Нейрони');
plot(X_test(1,:), X_test(2,:), 'r*', 'MarkerSize', 10, 'LineWidth', 2, 'DisplayName', 'Тестові точки');
title('Перевірка на тестових даних');
legend('show'); grid on; axis equal; hold off;