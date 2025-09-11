function [XW,YW]=hash_function(B,XTrain,YTrain,LTrain,param)

  id_nh = erase_hardsample_PSRH(XTrain,YTrain,LTrain,param);

m=3;
fprintf('......%d hash function iter...... \n\n',m);

ids = id_nh(randperm(length(id_nh),param.n_sel));
    Ss_ = (LTrain(id_nh,:)*LTrain(ids,:)'>=1); Ss_ = 2*Ss_-1;%生成相似性矩阵
    
%     文章中的噪声样本删除和偏差修正
B1=B(ids,:);%文中的B’
B2=B(id_nh,:);%文中的B
M1 = rand(size(B2));
M2 = rand(size(B2));
Q1 = B2;
Q2 = B2;
X=XTrain(id_nh,:);
Y=YTrain(id_nh,:);
for iter = 1:m
        T1 = B2 + Q1.*M1;
    T2 = B2 + Q2.*M2;
    XW = (X'*X+param.xi*eye(size(X,2)))\(X'*T1+X'*Ss_*B1*param.xi*param.nbits)/(eye(param.nbits)+B1'*B1*param.xi);
    YW = (Y'*Y+param.xi*eye(size(Y,2)))\(Y'*T2+Y'*Ss_*B1*param.xi*param.nbits)/(eye(param.nbits)+B1'*B1*param.xi);
       R1 = X*XW-B2;
    R2 = Y*YW-B2;

    M1 = max(R1.*Q1-1,0);
    M2 = max(R2.*Q2-1,0);
    
end   
    
end