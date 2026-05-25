% 1. Генерація 2D даних (6 кластерів, 48 точок)
clusters_2d = 6;
points_per_cluster_2d = 8;
std_dev_2d = 0.4;
centers_2d = [2 2; 2 8; 5 5; 8 2; 8 8; 5 2]'; 
X_2d = [];
for i = 1:clusters_2d
    X_2d = [X_2d, centers_2d(:, i) + std_dev_2d * randn(2, points_per_cluster_2d)];
end

% Тестуємо адекватну кількість нейронів: 2, 4, 6, 9, 12, 16
grid_dims = {[1 2], [2 2], [2 3], [3 3], [3 4], [4 4]}; 
num_neurons = [2, 4, 6, 9, 12, 16];
qe_hex = zeros(1, length(grid_dims));
qe_grid = zeros(1, length(grid_dims));

for i = 1:length(grid_dims)
    % Тестуємо hextop
    net_h = selforgmap(grid_dims{i}, 100, 3, 'hextop');
    net_h.trainParam.showWindow = false;
    net_h = train(net_h, X_2d);
    qe_hex(i) = mean(vecnorm(X_2d - net_h.IW{1}(vec2ind(net_h(X_2d)),:)', 2, 1));
    
    % Тестуємо gridtop
    net_g = selforgmap(grid_dims{i}, 100, 3, 'gridtop');
    net_g.trainParam.showWindow = false;
    net_g = train(net_g, X_2d);
    qe_grid(i) = mean(vecnorm(X_2d - net_g.IW{1}(vec2ind(net_g(X_2d)),:)', 2, 1));
end

% Крива Ліктя
figure('Name', 'Аналіз: Метод Ліктя', 'Position', [100, 100, 700, 500]);
plot(num_neurons, qe_hex, '-ob', 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', 'b'); hold on;
plot(num_neurons, qe_grid, '-sr', 'LineWidth', 2, 'MarkerSize', 8, 'MarkerFaceColor', 'r');
xline(6, '--k', 'Ідеальна кількість (6)', 'LabelVerticalAlignment', 'bottom', 'LineWidth', 1.5);
title('Залежність помилки від кількості нейронів (Метод "Ліктя")');
xlabel('Кількість нейронів у сітці'); ylabel('Середня помилка квантування (QE)');
legend('Гексагональна (hextop)', 'Прямокутна (gridtop)'); grid on; hold off;

% Візуальний доказ "мертвих" нейронів
net_ideal = selforgmap([2 3], 100, 3, 'hextop');
net_ideal.trainParam.showWindow = false; net_ideal = train(net_ideal, X_2d);

net_over = selforgmap([4 4], 100, 3, 'hextop');
net_over.trainParam.showWindow = false; net_over = train(net_over, X_2d);

figure('Name', 'Аналіз: Ідеал проти Надмірності', 'Position', [150, 150, 900, 400]);
subplot(1, 2, 1); plotsomhits(net_ideal, X_2d); title('Ідеальна сітка (2x3): Усі активні');
subplot(1, 2, 2); plotsomhits(net_over, X_2d); title('Надмірна сітка (4x4): "Мертві" нейрони');

figure('Name', 'Завдання 5: Оптимальна SOM 2D (Позиції ваг)');
plotsompos(net_ideal, X_2d);
title('Найкраща 2D SOM: Розмір [2 3], Топологія: hextop');

figure('Name', 'Завдання 5: U-Matrix 2D');
plotsomnd(net_ideal);
title('U-Matrix (межі кластерів 2D)');

figure('Name', 'SOM Topology');
plotsomtop(net_ideal);
title('Топологія (SOM Topology)');

figure('Name', 'SOM Neighbor Connections');
plotsomnc(net_ideal);
title('Зв''язки нейронів (Neighbor Connections)');

figure('Name', 'SOM Weight Planes');
plotsomplanes(net_ideal);
title('Площини ваг (Weight Planes)');

figure('Name', 'SOM Sample Hits');
plotsomhits(net_ideal, X_2d);
title('Кількість влучань (Sample Hits)');

net_ideal.trainParam.showWindow = true;
net_ideal.trainParam.epochs = 0; 
train(net_ideal, X_2d);
