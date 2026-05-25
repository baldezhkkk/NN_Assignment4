% 6. Підготовка 3D даних
clusters_3d = 4;
points_per_cluster_3d = 6;
std_dev_3d = 0.8;
% Центри завжди будуть генеруватися однаково завдяки фіксованому rng
centers_3d = 10 * rand(3, clusters_3d); 

X_3d = [];
for i = 1:clusters_3d
    cluster_pts = centers_3d(:, i) + std_dev_3d * randn(3, points_per_cluster_3d);
    X_3d = [X_3d, cluster_pts];
end

figure('Name', 'Завдання 6: Вхідні 3D дані');
plot3(X_3d(1,:), X_3d(2,:), X_3d(3,:), 'b.', 'MarkerSize', 15);
title('Розподіл 24 тривимірних векторів');
grid on;

% 7. Підбір топології для 3D SOM
% Логічні розміри сітки для вибірки з 24 точок (уникаємо "мертвих" нейронів)
sizes_3d = {[2 2], [2 3], [3 3], [4 4]}; 
topologies = {'gridtop', 'hextop'};
bestQE_3d = inf;
bestNet_3d = [];

for i = 1:length(sizes_3d)
    for t = 1:length(topologies)
        net_som3d = selforgmap(sizes_3d{i}, 100, 3, topologies{t});
        net_som3d.trainParam.showWindow = false;
        net_som3d = train(net_som3d, X_3d);

        Y_som3d = net_som3d(X_3d);
        W_som3d = net_som3d.IW{1};
        idx3d = vec2ind(Y_som3d);
        qe3d = mean(vecnorm(X_3d - W_som3d(idx3d,:)', 2, 1));

        if qe3d < bestQE_3d
            bestQE_3d = qe3d;
            bestNet_3d = net_som3d;
            bestSize_3d = sizes_3d{i};
            bestTopo_3d = topologies{t};
        end
    end
end

disp('--- Найкраща 3D SOM ---');
fprintf('Розмір: [%d %d]\n', bestSize_3d(1), bestSize_3d(2));
fprintf('Топологія: %s\n', bestTopo_3d);
fprintf('Помилка квантування: %.4f\n', bestQE_3d);

% Візуалізація
figure('Name', 'Завдання 7: Графіки 3D SOM');
subplot(1,2,1); plotsomtop(bestNet_3d); title('Топологія');
subplot(1,2,2); plotsomhits(bestNet_3d, X_3d); title('Влучання (Hits)');

figure('Name', 'Завдання 7: Ваги 3D SOM');
plotsompos(bestNet_3d, X_3d);
title('Розподіл нейронів у 3D просторі');

figure('Name', 'Завдання 7: U-Matrix 3D');
plotsomnd(bestNet_3d);
title('U-Matrix (межі кластерів 3D)');