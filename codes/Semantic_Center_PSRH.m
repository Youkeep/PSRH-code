function A = Semantic_Center_PSRH(LTrain,param)
   r = param.nbits;
  beta=param.beta;
m=13;%  7  ...i2t:0.7859,   t2i:0.8490   13 ...i2t:0.7865,   t2i:0.8490
c = size(LTrain,2);
C = NormalizeFea(LTrain,0)'*NormalizeFea(LTrain,0);
% fprintf('......%d proxy iter...... \n\n',m);
  

A = rand(r,c);
D = A;

    for iter = 1: m
    
    A = (D*D'+beta*eye(size(D,1)))\(D*C+beta*D);
    D = (A*A'+beta*eye(size(A,1)))\(A*C+beta*A); 
    
    end
   
end