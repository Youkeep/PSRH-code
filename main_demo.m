close all; clear ; 
addpath(genpath('./codes/'));

seed = 0;
rng('default');
rng(seed);
param.seed = seed;
 db = {'IAPRTC-12'};
% db = {'MIRFLICKR'};

% db = {'NUSWIDE10'};
hashmethods = {'PSRH'};
loopnbits = [64];
m=[5];
theta=[11];
 param.theta=theta;
alpha=[1];
% xi=[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,2,3,4,5,6,7];
%  theta=[1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,10,100];
% theta=[10,9,8,7,6,5,4,3,2,11,12];
  param.alpha = alpha;
xi=1e-2;
 beta=1e-1;
 param.xi = xi;
  param.beta = beta;
par_1 = numel(m);
% beta = [1e-4];
param.top_R = 0;
param.top_K = 1000;
param.pr_ind = [1:50:1000,1001];
param.pn_pos = [1:100:1000,1000];%与后面评估有关的设定
%循环遍历所有数据集
for dbi = 1%:5
    db_name = db{dbi}; param.db_name = db_name;
    
%     diary(['commandWindow_',db_name,'.txt']);
%     diary on;
%     
%     % load dataset

        load('dataset');
    
    
    if strcmp(db_name, 'MIRFLICKR')
        X = [I_tr; I_te]; Y = [T_tr; T_te]; L = [L_tr; L_te];
        R = randperm(size(L,1));
        queryInds = R(1:2000);
        sampleInds = R(2001:end);
        XTrain = X(sampleInds, :); YTrain = Y(sampleInds, :); LTrain = L(sampleInds, :);
        XTest = X(queryInds, :); YTest = Y(queryInds, :); LTest = L(queryInds, :);
        clear X Y L I_tr I_te T_tr T_te L_tr L_te
    
    elseif strcmp(db_name, 'IAPRTC-12')
        clear V_tr V_te
        X = [I_tr; I_te]; Y = [T_tr; T_te]; L = [L_tr; L_te];
        R = randperm(size(L,1));
        queryInds = R(1:2000);
        sampleInds = R(2001:end);
        XTrain = X(sampleInds, :); YTrain = Y(sampleInds, :); LTrain = L(sampleInds, :);
        XTest = X(queryInds, :); YTest = Y(queryInds, :); LTest = L(queryInds, :);
        clear X Y L I_tr I_te T_tr T_te L_tr L_te V_tr V_te
    
    elseif strcmp(db_name, 'NUSWIDE10')
        X = [I_tr; I_te]; Y = [T_tr; T_te]; L = [L_tr; L_te];
        R = randperm(size(L,1));
        queryInds = R(1:2000);
        sampleInds = R(2001:end);
        XTrain = X(sampleInds, :); YTrain = Y(sampleInds, :); LTrain = L(sampleInds, :);
        XTest = X(queryInds, :); YTest = Y(queryInds, :); LTest = L(queryInds, :);
        clear X Y L I_tr I_te T_tr T_te L_tr L_te
    
    elseif strcmp(db_name, 'MIRFLICKR_deep')
        R = randperm(size(X,1));
        queryInds = R(1:2000);
        sampleInds = R(2001:end);
        XTrain = X(sampleInds, :); YTrain = Y(sampleInds, :); LTrain = L(sampleInds, :);
        XTest = X(queryInds, :); YTest = Y(queryInds, :); LTest = L(queryInds, :);
        clear X Y L Y_pca
    
    elseif strcmp(db_name, 'NUSWIDE21_deep')
        R = randperm(size(X,1));
        queryInds = R(1:2000);
        sampleInds = R(2001:end);
        X = double(X);
        XTrain = X(sampleInds, :); YTrain = Y(sampleInds, :); LTrain = L(sampleInds, :);
        XTest = X(queryInds, :); YTest = Y(queryInds, :); LTest = L(queryInds, :);
        clear X Y L Latt500 XAll category_name
    end
    
    %% Label Format 将训练和测试的标签转换为稀疏矩阵形式，方便后续的计算。
    if isvector(LTrain)
        LTrain = sparse(1:length(LTrain), double(LTrain), 1); LTrain = full(LTrain);
        LTest = sparse(1:length(LTest), double(LTest), 1); LTest = full(LTest);
    end
    
    
    %% Methods
    eva_info = cell(length(hashmethods),length(loopnbits));%初始化一个 cell 数组 eva_info，用于存储不同哈希方法和不同哈希位数下的评估信息。
    total_res=[];%始化一个空数组，用于存储最终实验结果。

    for ii =1:length(loopnbits)%遍历不同的哈希位数
        fprintf('======%s: start %d bits encoding======\n\n',db_name,loopnbits(ii));
        param.nbits = loopnbits(ii);
        for jj = 1:length(hashmethods)%遍历不同的方法
           for kk=1:par_1;
                 param.m =m(kk);
               
%                      fprintf('beta %d\n',param.beta);
             rng(seed); 
            switch(hashmethods{jj})
              
                case 'PSRH'
                    fprintf('......%s start...... \n\n', 'PSRH');
                    PSRHparam = param;
                    eva_info_ = evaluate_PSRH(XTrain,YTrain,LTrain,XTest,YTest,LTest,PSRHparam);%调用evaluate_PSRH评估
             total_res = [total_res;eva_info_.Image_VS_Text_MAP,eva_info_.Text_VS_Image_MAP, param.nbits, param.m];%
            end
            eva_info{jj,ii} = eva_info_;%储存结果
            clear eva_info_
           end
        end
    end
    
    
    % MAP
    for ii = 1:length(loopnbits)
        for jj = 1:length(hashmethods)
            % MAP
            Image_VS_Text_MAP{jj,ii} = eva_info{jj,ii}.Image_VS_Text_MAP;
            Text_VS_Image_MAP{jj,ii} = eva_info{jj,ii}.Text_VS_Image_MAP;
    
       
    
            % Precision VS Recall
            Image_VS_Text_recall{jj,ii} = eva_info{jj,ii}.Image_VS_Text_recall(param.pr_ind)';
            Image_VS_Text_precision{jj,ii} = eva_info{jj,ii}.Image_VS_Text_precision(param.pr_ind)';
            Text_VS_Image_recall{jj,ii} = eva_info{jj,ii}.Text_VS_Image_recall(param.pr_ind)';
            Text_VS_Image_precision{jj,ii} = eva_info{jj,ii}.Text_VS_Image_precision(param.pr_ind)';
    
            % Top number Precision
            Image_To_Text_Precision{jj,ii} = eva_info{jj,ii}.Image_To_Text_Precision(param.pn_pos)';
            Text_To_Image_Precision{jj,ii,:} = eva_info{jj,ii}.Text_To_Image_Precision(param.pn_pos)';
    
            % time 
            trainT{jj,ii} = eva_info{jj,ii}.trainT;
            %compressT{jj,ii} = eva_info{jj,ii}.compressT;
            %testT{jj,ii} = eva_info{jj,ii}.testT;
        end
    end

    diary off;
    
    
    % Save
    result_URL = './results/';
    if ~isdir(result_URL)
        mkdir(result_URL);
    end
    result_name = [result_URL 'final_' db_name '_result' '.mat'];
    save(['m',db_name, num2str('_results'),'.mat'], 'total_res');
    save(result_name,'eva_info','loopnbits','hashmethods','param',...
        'XTrain','XTest','YTrain','YTest','LTrain','LTest',...
        'Image_VS_Text_MAP','Text_VS_Image_MAP',...%
        'trainT','Image_To_Text_Precision','Text_To_Image_Precision',...
        'Image_VS_Text_recall','Image_VS_Text_precision','Text_VS_Image_recall','Text_VS_Image_precision','-v7.3');

end