function V = generate_comspace(XTrain,YTrain,LTrain,param)
    %在param结构体中提取参数，最大迭代次数，学习率参数分别用于图像、文本和标签的更新。，正则化参数
    max_iter = 4;
    etax = param.etax; etay = param.etay; etal = param.etal;
    theta = param.theta;
  alpha=param.alpha;
    dV = param.dV;%共同空间的维度
%      fprintf('......%d comspace iter...... \n\n',max_iter);
    n = size(XTrain,1);%样本数
    dX = size(XTrain,2);%图像特征维度
    dY = size(YTrain,2);%文本特征维度
    dL = size(LTrain,2);%标签特征维度
    c=size(LTrain,2);
    W= randn(dV,c);
    V = randn(n,dV);
    for iter = 1:max_iter
        % U-step
        Ux = (XTrain'*XTrain*etax+theta*eye(dX)) \ (XTrain'*V*etax);
        Uy = (YTrain'*YTrain*etay+theta*eye(dY)) \ (YTrain'*V*etay);
        Ul = (LTrain'*LTrain*etal+theta*eye(dL)) \ (LTrain'*V*etal);
        
        W=((V'*V+(theta/alpha)*eye(dV)))\(alpha*V'*LTrain);
        
        % V-step
        V =( XTrain*Ux*etax+YTrain*Uy*etay+LTrain*Ul*etal+alpha*LTrain*W')/((etax+etay+etal)*eye(dV)+alpha*W*W');
    end
    
end