import cupy as np
import utils
from typing import *
import math

class SelfAttention:
    def __init__(self, model_dimension: int,
                 batch_size: int,
                 number_of_heads: int,
                 key_weights_optimizer: utils.Optimizer,
                 value_weights_optimizer: utils.Optimizer,
                 query_weights_optimizer: utils.Optimizer,
                 output_optimizer: utils.Optimizer,
                 need_masking: bool) -> None:
        self.model_dimension = model_dimension
        self.batch_size = batch_size
        self.sequence_length = -1
        
        self.key_weights_optimizer = key_weights_optimizer
        self.value_weights_optimizer = value_weights_optimizer
        self.query_weights_optimizer = query_weights_optimizer
        self.output_optimizer = output_optimizer

        self.number_of_heads = number_of_heads
        self.head_dimension = model_dimension // number_of_heads

        self.need_masking = need_masking

        #输入(batch_size, sequence_length, model_dimension)
        #投影矩阵 -> 参考PyTorch实现需要转置，不是论文实现(head_dimension, model_dimension) -> 相当于in=model_dimension out=head_dimension的线性层
        #投影后矩阵 -> (batch_size, sequence_length, head_dimension)

        #注意力矩阵 -> (batch_size, sequence_length, sequence_length)，按query(这里对应行)进行softmax
        #输出 -> (batch_size, sequence_length, head_dimension)


        #但是实际上，处理多头时，一般是直接把投影矩阵拼起来然后一起得到Q K V再拆分提升效率
        #所以W_Q W_K W_V仍然是输入=输出=model_dimension，相当于一个线性层
        #这种矩阵拼接也会影响权重初始化方式！！！！
        self.key_weights = np.zeros((model_dimension, model_dimension))
        self.value_weights = np.zeros((model_dimension, model_dimension))
        self.query_weights = np.zeros((model_dimension, model_dimension))

        self.output_weights = np.zeros((model_dimension, model_dimension))
        #偏置形状 -> (model_dimension, )
        self.biases = np.zeros((model_dimension))

        self.key_weights_gradient = None
        self.value_weights_gradient = None
        self.query_weights_gradient = None
        self.output_weights_gradient = None
        self.biases_gradient = None

        self.value_matrix = None
        self.query_matrix = None
        self.key_matrix = None
        self.processed_attention_matrix = None

        self.input = None


        #初始化
        #初始化权重
        #即使是多头注意力，参数都是一样的
        #这里把多头的矩阵拼一起了
        self.key_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        self.value_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        self.query_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        
        self.output_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        #偏置全0初始化
        self.biases = np.zeros(model_dimension)

        self.attention_output = None
        self.final_output = None

    def forward(self, input: np.typing.NDArray, padding_mask: np.typing.NDArray):
        #输入(batch_size, sequence_length, model_dimension)
        self.sequence_length = input.shape[1]

        #先计算三个
        W_k = self.key_weights
        W_q = self.query_weights
        W_v = self.value_weights

        b = self.biases

        X = input
        self.input = input

        #(batch_size, sequence_length, model_dimension)
        K = X @ W_k.T
        Q = X @ W_q.T
        V = X @ W_v.T

        #分头行动

        #(batch_size, sequence_length, number_of_heads, head_dimension)
        K = K.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension)
        Q = Q.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension)
        V = V.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension)

        #转置，@运算符只会在最后两个维度执行矩阵乘法，所以我们需要转置
        #(batch_size, number_of_heads, sequence_length, head_dimension)
        K = K.transpose(0, 2, 1, 3)
        Q = Q.transpose(0, 2, 1, 3)
        V = V.transpose(0, 2, 1, 3)

        self.key_matrix = K
        self.query_matrix = Q
        self.value_matrix = V

        K_T = K.transpose(0, 1, 3, 2)

        #(batch_size, number_of_heads, sequence_length, sequence_length)
        #点积排列为(q, k)，每一个query必须产生一个概率分布，这就是说是在行方向（最后一个维度）进行softmax
        #注意力矩阵的每一行对应一个query，每一行的和为1，是一个概率分布
        
        #注意力矩阵第i行第j列表示第i个查询对第j个key的查询结果，对应的是V中各个被提取特征（行）的线性组合
        #由于所有的padding位置不可以被关注，我们需要屏蔽所有列索引>L_valid的位置
        A_p = Q @ K_T / math.sqrt(self.head_dimension)

        if self.need_masking:
            mask = np.triu(np.ones((self.sequence_length, self.sequence_length)), k=1)
            mask = np.where(mask == 1, -np.inf, 0.0)
            A_p += mask 
        A_p += np.where(padding_mask.reshape(self.batch_size, 1, 1, -1), -np.inf, 0.0)

        #计算softmax
        #(batch_size, number_of_heads, sequence_length, 1)
        A_max = np.max(A_p, axis=-1, keepdims=True)
        #在最后一维广播
        #(batch_size, number_of_heads, sequence_length, sequence_length)
        A_adjust = A_p - A_max

        A = np.exp(A_adjust) / np.sum(np.exp(A_adjust), axis=-1, keepdims=True)

        self.processed_attention_matrix = A

        #(batch_size, number_of_heads, sequence_length, head_dimension)
        T = A @ V

        #合并头
        #先转置
        #(batch_size, sequence_length, number_of_heads, head_dimension)
        T = T.transpose(0, 2, 1, 3)
        #(batch_size, sequence_length, model_dimension)
        T = T.reshape(self.batch_size, -1, self.model_dimension)
        
        self.attention_output = T

        W_o = self.output_weights

        self.final_output = T @ W_o.T + b
        return self.final_output
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        sequence_length = upstream_loss_gradient.shape[1]
        #dL_da大小是(batch_size, sequence_length, model_dimension)
        dL_da = upstream_loss_gradient
        #(batch_size, sequence_length, model_dimension)
        T = self.attention_output
        W_o = self.output_weights

        #约定：使用分母布局(PyTorch使用的是分子布局)
        #a = T @ W_o.T + b
        #dL/W_o.T = T.T @ dL/da
        #dL/dW_o = (dL/da).T @ T
        #dL/dT = dL/da @ W_o

        dL_dW_o = dL_da.transpose(0, 2, 1) @ T
        dL_dW_o = np.mean(dL_dW_o, axis=0)

        dL_db = np.mean(dL_da, axis=(0, 1))
        dL_dT = dL_da @ W_o

        #dL_dT大小是(batch_size, sequence_length, sequence_length)
        #dL/dA = dL/dT @ V.T
        #dL/dV = A.T @ dL/dT
        V = self.value_matrix
        K = self.key_matrix
        Q = self.query_matrix
        A = self.processed_attention_matrix

        dL_dT = dL_dT.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension).transpose(0, 2, 1, 3)
        dL_dA = dL_dT @ V.transpose(0, 1, 3, 2)
        dL_dV = A.transpose(0, 1, 3, 2) @ dL_dT

        #dL/dA_ 
        #A_ = Q @ K.T
        #dL/dQ = dL/dA_ @ K
        #dL/dK.T = Q.T @ dL/dA_
        #dL/dK = dL/dA_.T @ Q

        #A (batch_size, number_of_heads, sequence_length, sequence_length)
        #dL_dA (batch_size, number_of_heads, sequence_length, sequence_length)
                
        #反向传播经过softmax
        dL_dS = A * (dL_dA - np.sum(A * dL_dA, axis=-1, keepdims=True))
        dL_dQK = dL_dS / math.sqrt(self.head_dimension)

        dL_dK = dL_dQK.transpose(0, 1, 3, 2) @ Q
        dL_dQ = dL_dQK @ K

        dL_dV = dL_dV.transpose(0, 2, 1, 3).reshape(self.batch_size, -1, self.model_dimension)
        dL_dK = dL_dK.transpose(0, 2, 1, 3).reshape(self.batch_size, -1, self.model_dimension)
        dL_dQ = dL_dQ.transpose(0, 2, 1, 3).reshape(self.batch_size, -1, self.model_dimension)

        #K = X @ W_K.T
        #dL/dX = dL/dK @ W_k
        #dL/W_K.T = X.T @ dL/dK
        #dL/W_K = (dL/dK).T @ X
        W_k = self.key_weights
        W_q = self.query_weights
        W_v = self.value_weights
        X = self.input

        dL_dX = dL_dK @ W_k + dL_dQ @ W_q + dL_dV @ W_v

        dL_dWk = (dL_dK.transpose(0, 2, 1) @ X).mean(axis=0)
        dL_dWq = (dL_dQ.transpose(0, 2, 1) @ X).mean(axis=0)
        dL_dWv = (dL_dV.transpose(0, 2, 1) @ X).mean(axis=0)

        self.key_weights_gradient = dL_dWk
        self.query_weights_gradient = dL_dWq
        self.value_weights_gradient = dL_dWv
        self.biases_gradient = dL_db
        self.output_weights_gradient = dL_dW_o

        return dL_dX
    
    def update(self):
        self.biases = self.output_optimizer.get_new_biases(self.biases, self.biases_gradient)
        self.output_weights = self.output_optimizer.get_new_weights(self.output_weights, self.output_weights_gradient)
        self.key_weights = self.key_weights_optimizer.get_new_weights(self.key_weights, self.key_weights_gradient)
        self.value_weights = self.value_weights_optimizer.get_new_weights(self.value_weights, self.value_weights_gradient)
        self.query_weights = self.query_weights_optimizer.get_new_weights(self.query_weights, self.query_weights_gradient)

        self.processed_attention_matrix = None
        self.attention_output = None
        self.final_output = None
        self.key_weights_gradient = None
        self.biases_gradient = None
        self.value_weights_gradient = None
        self.query_weights_gradient = None
        self.output_weights_gradient = None
        self.query_matrix = None
        self.key_matrix = None
        self.value_matrix = None
        self.input = None

class CrossAttention:
    def __init__(self, model_dimension: int,
                 batch_size: int,
                 number_of_heads: int,
                 key_weights_optimizer: utils.Optimizer,
                 value_weights_optimizer: utils.Optimizer,
                 query_weights_optimizer: utils.Optimizer,
                 output_optimizer: utils.Optimizer) -> None:
        self.model_dimension = model_dimension
        self.batch_size = batch_size
        self.sequence_length = -1
        
        self.key_weights_optimizer = key_weights_optimizer
        self.value_weights_optimizer = value_weights_optimizer
        self.query_weights_optimizer = query_weights_optimizer
        self.output_optimizer = output_optimizer

        self.number_of_heads = number_of_heads
        self.head_dimension = model_dimension // number_of_heads

        #输入(batch_size, sequence_length, model_dimension)
        #投影矩阵 -> 参考PyTorch实现需要转置，不是论文实现(head_dimension, model_dimension) -> 相当于in=model_dimension out=head_dimension的线性层
        #投影后矩阵 -> (batch_size, sequence_length, head_dimension)

        #注意力矩阵 -> (batch_size, sequence_length, sequence_length)，按query(这里对应行)进行softmax
        #输出 -> (batch_size, sequence_length, head_dimension)


        #但是实际上，处理多头时，一般是直接把投影矩阵拼起来然后一起得到Q K V再拆分提升效率
        #所以W_Q W_K W_V仍然是输入=输出=model_dimension，相当于一个线性层
        #这种矩阵拼接也会影响权重初始化方式！！！！
        self.key_weights = np.zeros((model_dimension, model_dimension))
        self.value_weights = np.zeros((model_dimension, model_dimension))
        self.query_weights = np.zeros((model_dimension, model_dimension))

        self.output_weights = np.zeros((model_dimension, model_dimension))
        #偏置形状 -> (model_dimension, )
        self.biases = np.zeros((model_dimension))

        self.key_weights_gradient = None
        self.value_weights_gradient = None
        self.query_weights_gradient = None
        self.output_weights_gradient = None
        self.biases_gradient = None

        self.value_matrix = None
        self.query_matrix = None
        self.key_matrix = None
        self.processed_attention_matrix = None

        self.input = None

        self.output_from_encoder = None


        #初始化
        #初始化权重
        #即使是多头注意力，参数都是一样的
        #这里把多头的矩阵拼一起了
        self.key_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        self.value_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        self.query_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        
        self.output_weights = np.random.normal(0, 0.02, (model_dimension, model_dimension))
        #偏置全0初始化
        self.biases = np.zeros(model_dimension)

        self.attention_output = None
        self.final_output = None

    def forward(self, input: np.typing.NDArray, output_from_encoder: np.typing.NDArray, padding_mask: np.typing.NDArray):
        #输入(batch_size, sequence_length, model_dimension)
        self.sequence_length = input.shape[1]
        
        self.output_from_encoder = output_from_encoder

        #先计算三个
        W_k = self.key_weights
        W_q = self.query_weights
        W_v = self.value_weights

        b = self.biases

        X = input
        X_ = self.output_from_encoder
        self.input = input

        #(batch_size, sequence_length, model_dimension)
        K = X_ @ W_k.T
        Q = X @ W_q.T
        V = X_ @ W_v.T

        #分头行动

        #(batch_size, sequence_length, number_of_heads, head_dimension)
        K = K.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension)
        Q = Q.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension)
        V = V.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension)

        #转置，@运算符只会在最后两个维度执行矩阵乘法，所以我们需要转置
        #(batch_size, number_of_heads, sequence_length, head_dimension)
        K = K.transpose(0, 2, 1, 3)
        Q = Q.transpose(0, 2, 1, 3)
        V = V.transpose(0, 2, 1, 3)

        self.key_matrix = K
        self.query_matrix = Q
        self.value_matrix = V

        K_T = K.transpose(0, 1, 3, 2)

        #(batch_size, number_of_heads, sequence_length, sequence_length)
        #点积排列为(q, k)，每一个query必须产生一个概率分布，这就是说是在行方向（最后一个维度）进行softmax
        A_p = Q @ K_T / math.sqrt(self.head_dimension)

        A_p += np.where(padding_mask.reshape(self.batch_size, 1, 1, -1), -np.inf, 0.0)

        #计算softmax
        #(batch_size, number_of_heads, sequence_length, 1)
        A_max = np.max(A_p, axis=-1, keepdims=True)
        #在最后一维广播
        #(batch_size, number_of_heads, sequence_length, sequence_length)
        A_adjust = A_p - A_max

        A = np.exp(A_adjust) / np.sum(np.exp(A_adjust), axis=-1, keepdims=True)

        self.processed_attention_matrix = A

        #(batch_size, number_of_heads, sequence_length, head_dimension)
        T = A @ V

        #合并头
        #先转置
        #(batch_size, sequence_length, number_of_heads, head_dimension)
        T = T.transpose(0, 2, 1, 3)
        #(batch_size, sequence_length, model_dimension)
        T = T.reshape(self.batch_size, -1, self.model_dimension)
        
        self.attention_output = T

        W_o = self.output_weights

        self.final_output = T @ W_o.T + b
        return self.final_output
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        sequence_length = upstream_loss_gradient.shape[1]
        #dL_da大小是(batch_size, sequence_length, model_dimension)
        dL_da = upstream_loss_gradient

        #(batch_size, sequence_length, model_dimension)
        T = self.attention_output
        W_o = self.output_weights

        #约定：使用分母布局(PyTorch使用的是分子布局)
        #a = T @ W_o.T + b
        #dL/W_o.T = T.T @ dL/da
        #dL/dW_o = (dL/da).T @ T
        #dL/dT = dL/da @ W_o

        dL_dW_o = dL_da.transpose(0, 2, 1) @ T
        dL_dW_o = np.mean(dL_dW_o, axis=0)

        dL_db = np.mean(dL_da, axis=(0, 1))
        dL_dT = dL_da @ W_o

        #dL_dT大小是(batch_size, sequence_length, sequence_length)
        #dL/dA = dL/dT @ V.T
        #dL/dV = A.T @ dL/dT
        V = self.value_matrix
        K = self.key_matrix
        Q = self.query_matrix
        A = self.processed_attention_matrix

        dL_dT = dL_dT.reshape(self.batch_size, -1, self.number_of_heads, self.head_dimension).transpose(0, 2, 1, 3)
        dL_dA = dL_dT @ V.transpose(0, 1, 3, 2)
        dL_dV = A.transpose(0, 1, 3, 2) @ dL_dT

        #dL/dA_ 
        #A_ = Q @ K.T
        #dL/dQ = dL/dA_ @ K
        #dL/dK.T = Q.T @ dL/dA_
        #dL/dK = dL/dA_.T @ Q

        #A (batch_size, number_of_heads, sequence_length, sequence_length)
        #dL_dA (batch_size, number_of_heads, sequence_length, sequence_length)
                
        #反向传播经过softmax
        dL_dS = A * (dL_dA - np.sum(A * dL_dA, axis=-1, keepdims=True))
        dL_dQK = dL_dS / math.sqrt(self.head_dimension)

        dL_dK = dL_dQK.transpose(0, 1, 3, 2) @ Q
        dL_dQ = dL_dQK @ K

        dL_dV = dL_dV.transpose(0, 2, 1, 3).reshape(self.batch_size, -1, self.model_dimension)
        dL_dK = dL_dK.transpose(0, 2, 1, 3).reshape(self.batch_size, -1, self.model_dimension)
        dL_dQ = dL_dQ.transpose(0, 2, 1, 3).reshape(self.batch_size, -1, self.model_dimension)

        #K = X @ W_K.T
        #dL/dX = dL/dK @ W_k
        #dL/W_K.T = X.T @ dL/dK
        #dL/W_K = (dL/dK).T @ X
        W_k = self.key_weights
        W_q = self.query_weights
        W_v = self.value_weights
        X = self.input
        X_ = self.output_from_encoder

        dL_dX = dL_dQ @ W_q
        dL_dX_ = dL_dK @ W_k + dL_dV @ W_v

        dL_dWk = (dL_dK.transpose(0, 2, 1) @ X_).mean(axis=0)
        dL_dWq = (dL_dQ.transpose(0, 2, 1) @ X).mean(axis=0)
        dL_dWv = (dL_dV.transpose(0, 2, 1) @ X_).mean(axis=0)

        self.key_weights_gradient = dL_dWk
        self.query_weights_gradient = dL_dWq
        self.value_weights_gradient = dL_dWv
        self.biases_gradient = dL_db
        self.output_weights_gradient = dL_dW_o

        return dL_dX, dL_dX_
    
    def update(self):
        self.biases = self.output_optimizer.get_new_biases(self.biases, self.biases_gradient)
        self.output_weights = self.output_optimizer.get_new_weights(self.output_weights, self.output_weights_gradient)
        self.key_weights = self.key_weights_optimizer.get_new_weights(self.key_weights, self.key_weights_gradient)
        self.value_weights = self.value_weights_optimizer.get_new_weights(self.value_weights, self.value_weights_gradient)
        self.query_weights = self.query_weights_optimizer.get_new_weights(self.query_weights, self.query_weights_gradient)

        
        self.processed_attention_matrix = None
        self.attention_output = None
        self.final_output = None
        self.key_weights_gradient = None
        self.biases_gradient = None
        self.value_weights_gradient = None
        self.query_weights_gradient = None
        self.output_weights_gradient = None
        self.query_matrix = None
        self.key_matrix = None
        self.value_matrix = None
        self.input = None
        self.output_from_encoder = None

class SwiGLUFeedForwardNetwork:
    def __init__(self, model_dimension: int,
                 batch_size: int,
                 input_layer_optimizer: utils.Optimizer,
                 output_layer_optimizer: utils.Optimizer,
                 gate_optimizer: utils.Optimizer,
                 need_biases: bool) -> None:
        self.model_dimension = model_dimension
        self.input_layer_optimizer = input_layer_optimizer
        self.output_layer_optimizer = output_layer_optimizer
        self.gate_optimizer = gate_optimizer

        self.need_biases = need_biases

        self.input_layer_weights = np.random.normal(0, 0.02, (4 * model_dimension, model_dimension))
        self.output_layer_weights = np.random.normal(0, 0.02, (model_dimension, 4 * model_dimension))
        self.gate_weights = np.random.normal(0, 0.02, (4 * model_dimension, model_dimension))
        self.input_layer_biases = np.zeros(4 * model_dimension)
        self.output_layer_biases = np.zeros(model_dimension)

        self.input_layer_weights_gradient = None
        self.input_layer_biases_gradient = None
        self.gate_weights_gradient = None
        self.output_layer_weights_gradient = None
        self.output_layer_biases_gradient = None

        self.final_output = None
        self.gate_matrix = None
        self.gate_output = None
        self.gate_weighted_output = None
        self.input = None
        self.input_layer_output = None



    def forward(self, input: np.typing.NDArray):
        #输入(batch_size, sequence_length, model_dimension)
        W_g = self.gate_weights
        W_u = self.input_layer_weights
        W_d = self.output_layer_weights

        b_u = self.input_layer_biases
        b_d = self.output_layer_biases

        X = input
        self.input = input

        g = X @ W_g.T
        self.gate_matrix = g

        u = X @ W_u.T

        if self.need_biases:
            u += b_u

        self.input_layer_output = u

        s = g * utils.sigmoid_vector(g)
        self.gate_output = s

        h = s * u
        self.gate_weighted_output = h

        y = h @ W_d.T

        if self.need_biases:
            y += b_d

        self.final_output = y

        return y
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        dL_dy = upstream_loss_gradient

        h = self.gate_weighted_output

        dL_dWd = (dL_dy.transpose(0, 2, 1) @ h).mean(axis=0)
        dL_dbd = np.mean(dL_dy, axis=(0, 1))

        Wd = self.output_layer_weights

        dL_dh = dL_dy @ Wd

        u = self.input_layer_output

        SiLU_g = self.gate_output
        g = self.gate_matrix
        s = self.gate_output
        
        # Correct SiLU derivative: d/dx[x*sigmoid(x)] = sigmoid(x) * (1 + x*(1-sigmoid(x)))
        sigmoid_g = utils.sigmoid_vector(g)
        silu_derivative = sigmoid_g * (1 + g * (1 - sigmoid_g))
        
        dL_dg = dL_dh * u * silu_derivative
        dL_du = dL_dh * s

        X = self.input

        dL_dWu = (dL_du.transpose(0, 2, 1) @ X).mean(axis=0)
        dL_dbu = np.mean(dL_du, axis=(0, 1))

        Wg = self.gate_weights
        Wu = self.input_layer_weights
        dL_dWg = (dL_dg.transpose(0, 2, 1) @ X).mean(axis=0)

        dL_dX = dL_dg @ Wg + dL_du @ Wu

        self.output_layer_weights_gradient = dL_dWd
        self.output_layer_biases_gradient = dL_dbd
        self.input_layer_weights_gradient = dL_dWu
        self.input_layer_biases_gradient = dL_dbu
        self.gate_weights_gradient = dL_dWg

        return dL_dX
    
    def update(self):
        self.output_layer_weights = self.output_layer_optimizer.get_new_weights(self.output_layer_weights, self.output_layer_weights_gradient)
        self.input_layer_weights = self.input_layer_optimizer.get_new_weights(self.input_layer_weights, self.input_layer_weights_gradient)
        if self.need_biases:
            self.output_layer_biases = self.output_layer_optimizer.get_new_biases(self.output_layer_biases, self.output_layer_biases_gradient)
            self.input_layer_biases = self.input_layer_optimizer.get_new_biases(self.input_layer_biases, self.input_layer_biases_gradient)
        self.gate_weights = self.gate_optimizer.get_new_weights(self.gate_weights, self.gate_weights_gradient)

        self.input_layer_biases_gradient = None
        self.input_layer_weights_gradient = None
        self.output_layer_biases_gradient = None
        self.output_layer_weights_gradient = None
        self.gate_output = None
        self.final_output = None
        self.input_layer_output = None
        self.gate_weighted_output = None
        self.gate_matrix = None
        self.input = None

class LayerNorm:
    def __init__(self, model_dimension: int,
                 optimizer: utils.Optimizer,
                 batch_size: int):
        self.model_dimension = model_dimension
        self.batch_size = batch_size

        self.gamma = np.ones(model_dimension)
        self.beta = np.zeros(model_dimension)

        self.gamma_gradient = None
        self.beta_gradient = None

        self.normalized_input = None

        self.average = None
        self.variance = None

        self.optimizer = optimizer

    def forward(self, input: np.typing.NDArray):
        average = np.mean(input, axis=-1, keepdims=True)
        variance = np.var(input, axis=-1, keepdims=True) + 1e-9

        self.average = average
        self.variance = variance

        input = (input - average) / np.sqrt(variance)

        output = input * self.gamma + self.beta

        self.normalized_input = input

        return output

    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        dL_dy = upstream_loss_gradient

        dL_db = np.mean(dL_dy, axis=(0, 1))
        self.beta_gradient = dL_db

        dL_dgamma = np.mean(dL_dy * self.normalized_input, axis=(0, 1))
        self.gamma_gradient = dL_dgamma

        dL_dz = dL_dy * self.gamma

        z = self.normalized_input

        dL_dx = (1 / np.sqrt(self.variance)) * (dL_dz - dL_dz.mean(axis=-1, keepdims=True) - z * (z * dL_dz).mean(axis=-1, keepdims=True))

        return dL_dx
    
    def update(self):
        self.beta = self.optimizer.get_new_biases(self.beta, self.beta_gradient)
        self.gamma = self.optimizer.get_new_weights(self.gamma, self.gamma_gradient)

        self.beta_gradient = None
        self.gamma_gradient = None
        self.normalized_input = None
        self.average = None
        self.variance = None
    
class TransformerEncoder:
    def __init__(self, model_dimension: int,
                 batch_size: int,
                 number_of_heads: int,
                 learning_rate: float,
                 need_biases: bool,
                 dropout_probability: float) -> None:
        self.model_dimension = model_dimension
        self.batch_size = batch_size
        self.number_of_heads = number_of_heads
        self.head_dimension = model_dimension // number_of_heads

        self.need_biases = need_biases

        self.self_attention = SelfAttention(model_dimension, batch_size,
                                            number_of_heads, utils.Adam(learning_rate),
                                            utils.Adam(learning_rate), utils.Adam(learning_rate),
                                            utils.Adam(learning_rate), False)
        
        self.layer_norm1 = LayerNorm(model_dimension, utils.Adam(learning_rate), batch_size)

        self.feed_forward_network = SwiGLUFeedForwardNetwork(model_dimension, batch_size, utils.Adam(learning_rate), utils.Adam(learning_rate), utils.Adam(learning_rate),
                                                             need_biases)
        
        self.layer_norm2 = LayerNorm(model_dimension, utils.Adam(learning_rate), batch_size)

        #dropout仍在残差连接点之前
        self.dropout1 = DropoutLayer(dropout_probability)
        self.dropout2 = DropoutLayer(dropout_probability)

    def forward(self, input: np.typing.NDArray, padding_mask: np.typing.NDArray):
        input_norm = self.layer_norm1.forward(input)
        attention_output = self.self_attention.forward(input_norm, padding_mask)
        attention_output = self.dropout1.forward(attention_output)
        attention_output += input
        attention_output_norm = self.layer_norm2.forward(attention_output)
        ffn_output = self.feed_forward_network.forward(attention_output_norm)
        ffn_output = self.dropout2.forward(ffn_output)
        ffn_output += attention_output
        return ffn_output
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        ffn_loss_gradient = self.dropout2.backward(upstream_loss_gradient)
        ffn_loss_gradient = self.feed_forward_network.backward(ffn_loss_gradient)
        ffn_loss_gradient_norm = self.layer_norm2.backward(ffn_loss_gradient)
        ffn_loss_gradient_norm += upstream_loss_gradient

        attention_gradient = self.dropout1.backward(ffn_loss_gradient_norm)
        attention_gradient = self.self_attention.backward(attention_gradient)
        attention_gradient_norm = self.layer_norm1.backward(attention_gradient)
        attention_gradient_norm += ffn_loss_gradient_norm

        return attention_gradient_norm
    
    def update(self):
        self.layer_norm1.update()
        self.layer_norm2.update()

        self.self_attention.update()
        self.feed_forward_network.update()
    
    def set_learning_rate(self, learning_rate: float):
        self.self_attention.output_optimizer.learning_rate = learning_rate
        self.self_attention.key_weights_optimizer.learning_rate = learning_rate
        self.self_attention.query_weights_optimizer.learning_rate = learning_rate
        self.self_attention.value_weights_optimizer.learning_rate = learning_rate
        self.layer_norm1.optimizer.learning_rate = learning_rate
        self.layer_norm2.optimizer.learning_rate = learning_rate
        self.feed_forward_network.output_layer_optimizer.learning_rate = learning_rate
        self.feed_forward_network.gate_optimizer.learning_rate = learning_rate
        self.feed_forward_network.input_layer_optimizer.learning_rate = learning_rate

    def set_batch_size(self, batch_size: int):
        self.batch_size = batch_size
        self.self_attention.batch_size = batch_size
        self.layer_norm1.batch_size = batch_size
        self.layer_norm2.batch_size = batch_size

    def switch(self, mode: Literal['training', 'reasoning']):
        self.dropout1.switch(mode)
        self.dropout2.switch(mode)


class TransformerDecoder:
    def __init__(self, model_dimension: int,
                 batch_size: int,
                 number_of_heads: int,
                 learning_rate: float,
                 need_biases: bool,
                 dropout_probability: float) -> None:
        self.model_dimension = model_dimension
        self.batch_size = batch_size
        self.number_of_heads = number_of_heads
        self.head_dimension = model_dimension // number_of_heads

        self.need_biases = need_biases

        self.self_attention = SelfAttention(model_dimension, batch_size,
                                            number_of_heads, utils.Adam(learning_rate),
                                            utils.Adam(learning_rate), utils.Adam(learning_rate),
                                            utils.Adam(learning_rate), True)
        
        self.layer_norm1 = LayerNorm(model_dimension, utils.Adam(learning_rate), batch_size)

        self.cross_attention = CrossAttention(model_dimension, batch_size,
                                            number_of_heads, utils.Adam(learning_rate),
                                            utils.Adam(learning_rate), utils.Adam(learning_rate),
                                            utils.Adam(learning_rate))

        self.layer_norm2 = LayerNorm(model_dimension, utils.Adam(learning_rate), batch_size)

        self.feed_forward_network = SwiGLUFeedForwardNetwork(model_dimension, batch_size, utils.Adam(learning_rate), utils.Adam(learning_rate), utils.Adam(learning_rate),
                                                             need_biases)
        
        self.layer_norm3 = LayerNorm(model_dimension, utils.Adam(learning_rate), batch_size)

        self.dropout1 = DropoutLayer(dropout_probability)
        self.dropout2 = DropoutLayer(dropout_probability)
        self.dropout3 = DropoutLayer(dropout_probability)


    def forward(self, input: np.typing.NDArray, encoder_output: np.typing.NDArray, target_padding_mask: np.typing.NDArray, encoder_padding_mask: np.typing.NDArray):
        input_norm = self.layer_norm1.forward(input)
        self_attention_output = self.self_attention.forward(input_norm, target_padding_mask)
        self_attention_output = self.dropout1.forward(self_attention_output)
        self_attention_output += input

        self_attention_output_norm = self.layer_norm2.forward(self_attention_output)
        cross_attention_output = self.cross_attention.forward(self_attention_output_norm, encoder_output, encoder_padding_mask)
        cross_attention_output = self.dropout2.forward(cross_attention_output)
        cross_attention_output += self_attention_output

        cross_attention_output_norm = self.layer_norm3.forward(cross_attention_output)
        ffn_output = self.feed_forward_network.forward(cross_attention_output_norm)
        ffn_output = self.dropout3.forward(ffn_output)
        ffn_output += cross_attention_output

        return ffn_output
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        ffn_loss_gradient = self.dropout3.backward(upstream_loss_gradient)
        ffn_loss_gradient = self.feed_forward_network.backward(ffn_loss_gradient)
        ffn_loss_gradient_norm = self.layer_norm3.backward(ffn_loss_gradient)
        ffn_loss_gradient_norm += upstream_loss_gradient

        cross_attention_gradient = self.dropout2.backward(ffn_loss_gradient_norm)
        cross_attention_gradient, dL_dX_ = self.cross_attention.backward(cross_attention_gradient)
        cross_attention_gradient_norm = self.layer_norm2.backward(cross_attention_gradient)
        cross_attention_gradient_norm += ffn_loss_gradient_norm

        self_attention_gradient = self.dropout1.backward(cross_attention_gradient_norm)
        self_attention_gradient = self.self_attention.backward(self_attention_gradient)
        self_attention_gradient_norm = self.layer_norm1.backward(self_attention_gradient)
        self_attention_gradient_norm += cross_attention_gradient_norm

        return self_attention_gradient_norm, dL_dX_
    
    def update(self):
        self.layer_norm1.update()
        self.layer_norm2.update()
        self.layer_norm3.update()

        self.self_attention.update()
        self.feed_forward_network.update()
        self.cross_attention.update()

    def set_learning_rate(self, learning_rate: float):
        self.self_attention.output_optimizer.learning_rate = learning_rate
        self.self_attention.key_weights_optimizer.learning_rate = learning_rate
        self.self_attention.query_weights_optimizer.learning_rate = learning_rate
        self.self_attention.value_weights_optimizer.learning_rate = learning_rate
        self.cross_attention.output_optimizer.learning_rate = learning_rate
        self.cross_attention.key_weights_optimizer.learning_rate = learning_rate
        self.cross_attention.query_weights_optimizer.learning_rate = learning_rate
        self.cross_attention.value_weights_optimizer.learning_rate = learning_rate
        self.layer_norm1.optimizer.learning_rate = learning_rate
        self.layer_norm2.optimizer.learning_rate = learning_rate
        self.layer_norm3.optimizer.learning_rate = learning_rate
        self.feed_forward_network.output_layer_optimizer.learning_rate = learning_rate
        self.feed_forward_network.gate_optimizer.learning_rate = learning_rate
        self.feed_forward_network.input_layer_optimizer.learning_rate = learning_rate

    def set_batch_size(self, batch_size: int):
        self.batch_size = batch_size
        self.self_attention.batch_size = batch_size
        self.cross_attention.batch_size = batch_size
        self.layer_norm1.batch_size = batch_size
        self.layer_norm2.batch_size = batch_size
        self.layer_norm3.batch_size = batch_size

    def switch(self, mode: Literal['training', 'reasoning']):
        self.dropout1.switch(mode)
        self.dropout2.switch(mode)
        self.dropout3.switch(mode)

class LinearLayer:
    def __init__(self, input_dimension: int, output_dimension: int, activation: Literal['sigmoid','relu','tanh','none'], 
                 initialization: Literal['kaiming_normal','xavier_normal'],
                 optimizer: utils.Optimizer,
                 batch_size: int,
                 need_biases: bool):
        #基本信息
        self.input_dimension = input_dimension
        self.output_dimension = output_dimension
        self.batch_size = batch_size

        self.need_biases = need_biases

        #神经元数量是output_dimension
        self.number_of_neurons = output_dimension

        self.weight_shape = (output_dimension, input_dimension, )
        self.biases_shape = (output_dimension, )

        #激活函数及其导函数
        activation_choices = {'sigmoid':utils.sigmoid_vector,
                              'relu':utils.relu_vector,
                              'tanh':utils.tanh_vector,
                              'none':utils.none_vector}
        activation_derivative_choices = {'sigmoid':utils.sigmoid_derivative_vector,
                              'relu':utils.relu_derivative_vector,
                              'tanh':utils.tanh_derivative_vector,
                              'none':utils.none_derivative_vector}
        self.activation = activation_choices[activation]
        self.activation_derivative = activation_derivative_choices[activation]

        #初始化
        #初始化权重
        if initialization == 'kaiming_normal':
            self.weights = np.random.normal(0, math.sqrt(2 / input_dimension), self.weight_shape)
        elif initialization == 'xavier_normal':
            self.weights = np.random.normal(0, math.sqrt(2 / (input_dimension + output_dimension)), self.weight_shape)
            xavier_adjust = {'sigmoid':1,
                             'relu':math.sqrt(2),
                             'tanh':4,
                             'none':1}
            self.weights *= xavier_adjust[activation]
        #初始化偏置项
        self.biases = np.zeros(self.biases_shape)

        #状态标志位与状态存储
        #是否已传播与更新
        self.forwarded = False
        self.backwarded = False
        self.updated = False
        #前向传播状态
        self.input_vector = None
        self.output_vector = None
        self.unactivated_output_vector = None
        #只包含平均梯度
        #矩阵
        self.weights_loss_gradient = None
        #梯度向量
        self.biases_loss_gradient = None

        #优化器
        self.optimizer = optimizer
        

    #前向传播
    def forward(self, input_vector: np.typing.NDArray):
        self.updated = False
        
        x = input_vector
        W = self.weights
        b = self.biases
        f = self.activation

        z = x @ W.T

        if self.need_biases:
            z += b

        a = f(z)

        self.input_vector = x
        self.output_vector = a
        self.unactivated_output_vector = z

        #更新标志
        self.forwarded = True

        return a
    
    #反向传播
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        dL_da = upstream_loss_gradient
        #注意第一个不是input_vector
        da_dz = self.activation_derivative(self.unactivated_output_vector, self.output_vector)
        x = self.input_vector
        W = self.weights

        dL_dz = dL_da * da_dz

        
        dL_dW = dL_dz.transpose(0, 2, 1) @ x
        dL_dW = np.mean(dL_dW, axis=0)

        dL_db = np.mean(dL_dz, axis=(0, 1))

        dL_dx = dL_dz @ W

        self.weights_loss_gradient = dL_dW
        self.biases_loss_gradient = dL_db
        return dL_dx
    
    #更新权重与偏置项
    def update(self):
        self.weights = self.optimizer.get_new_weights(self.weights, self.weights_loss_gradient)
        if self.need_biases:
            self.biases = self.optimizer.get_new_biases(self.biases, self.biases_loss_gradient)

        self.biases_loss_gradient = None
        self.weights_loss_gradient = None
        self.output_vector = None
        self.unactivated_output_vector = None
        self.input_vector = None

class SoftmaxLayer:
    def __init__(self, input_dimension: int,
                 batch_size: int):
        self.input_dimension = input_dimension
        self.batch_size = batch_size

        self.output = None

        self.forwarded = False
        self.backwarded = False

    def forward(self, input_vector: np.typing.NDArray):
        self.forwarded = True

        #计算softmax
        z = np.max(input_vector, axis=-1, keepdims=True)

        self.output = np.exp(input_vector - z) / np.sum(np.exp(input_vector - z), axis=-1, keepdims=True)

        return self.output

    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        #a = softmax(z)
        self.backwarded = True
        dL_da = upstream_loss_gradient
        a = self.output

        #对每个向量进行点积
        weighted_sum = np.sum(a * dL_da, axis=-1, keepdims=True)
        dL_dz = a * (dL_da - weighted_sum)
        return dL_dz
    
    def update(self):
        self.backwarded = False
        self.forwarded = False

class SinusoidalPositionalEncoding:
    def __init__(self, maximum_length: int, model_dimension: int, 
                 optimizer: utils.Optimizer, batch_size: int):
        self.maximum_length = maximum_length
        self.model_dimension = model_dimension
        self.batch_size = batch_size
        self.optimizer = optimizer

        pe = np.zeros((maximum_length, model_dimension))
        position = np.arange(0, maximum_length).reshape(maximum_length, 1)
        div_term = np.exp(np.arange(0, model_dimension, 2) * (-math.log(10000) / model_dimension))

        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)

        self.pe = pe

        #pe:(maximum_length, model_dimension)

    
    def forward(self, input: np.typing.NDArray):
        #(batch_size, sequence_length, model_dimension)
        sequence_length = input.shape[1]
        return self.pe.reshape(1, self.maximum_length, self.model_dimension)[:, :sequence_length, :]
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        return upstream_loss_gradient
    
class EmbeddingLayer:
    def __init__(self, vocalbulary_size: int, model_dimension: int,
                 optimizer: utils.Optimizer,
                 batch_size: int):
        self.vocabulary_size = vocalbulary_size
        self.model_dimension = model_dimension
        self.batch_size = batch_size

        self.optimizer = optimizer
        #特殊:这里使用(input_dimension, output_dimension)以加速forward，这和上面的约定刚好相反
        self.embedding_matrix = np.random.normal(0, model_dimension ** (-0.5), (vocalbulary_size, model_dimension))

        self.indexes = None
        self.unique_index = None
        self.gradient = None

    def forward(self, input: np.typing.NDArray):
        #(batch_size, sequence_length, vocalbulary_size)
        indexes = input.argmax(axis=-1) #(batch_size, sequence_length)
        self.indexes = indexes #(batch_size, sequence_length)
        #(batch_size, sequence_length) -> (batch_size, sequence_length, model_dimension) -> (batch_size, sequence_length, model_dimension)
        result = self.embedding_matrix[indexes, :]
        return result
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        #(batch_size, sequence_length, model_dimension)
        sequence_length = upstream_loss_gradient.shape[1]
        upstream_loss_gradient_flat = upstream_loss_gradient.reshape(-1, self.model_dimension) #->(batch_size * sequence_length, model_dimension)
        index_flat = self.indexes.reshape(-1) #->(batch_size * sequence_length)
        unique_index, inverse, counts = np.unique(index_flat, return_inverse=True, return_counts=True)
        self.unique_index = unique_index
        sum_grad = np.zeros((self.vocabulary_size, self.model_dimension))
        #只有add_at能正确处理含重复下标索引的加和，直接使用下标索引会出错！
        np.add.at(sum_grad, inverse, upstream_loss_gradient_flat)  # 按 inverse 累加
        self.gradient = sum_grad

    def update(self):
        self.embedding_matrix[self.unique_index] = self.optimizer.get_new_weights(self.embedding_matrix[self.unique_index], self.gradient[self.unique_index])

        self.indexes = None
        self.unique_index = None
        self.gradient = None

class TrainablePositionalEncoding:
    def __init__(self, maximum_length: int, model_dimension: int,
                 optimizer: utils.Optimizer,
                 batch_size: int):
        self.maximum_length = maximum_length
        self.model_dimension = model_dimension
        self.batch_size = batch_size

        self.optimizer = optimizer
        #特殊:这里使用(input_dimension, output_dimension)以加速forward，这和上面的约定刚好相反
        self.embedding_matrix = np.random.normal(0, model_dimension ** (-0.5), (maximum_length, model_dimension))

        self.indexes = None
        self.unique_index = None
        self.gradient = None

    def forward(self, input: np.typing.NDArray):
        #(batch_size, sequence_length, vocalbulary_size)
        indexes = np.tile(np.arange(0, self.maximum_length).reshape(1, -1), reps=(self.batch_size, 1)) #(batch_size, sequence_length)
        self.indexes = indexes #(batch_size, sequence_length)
        #(batch_size, sequence_length) -> (batch_size, sequence_length, model_dimension) -> (batch_size, sequence_length, model_dimension)
        result = self.embedding_matrix[indexes, :]
        return result
    
    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        #(batch_size, sequence_length, model_dimension)
        sequence_length = upstream_loss_gradient.shape[1]
        upstream_loss_gradient_flat = upstream_loss_gradient.reshape(-1, self.model_dimension) #->(batch_size * sequence_length, model_dimension)
        index_flat = self.indexes.reshape(-1) #->(batch_size * sequence_length)
        unique_index, inverse, counts = np.unique(index_flat, return_inverse=True, return_counts=True)
        self.unique_index = unique_index
        sum_grad = np.zeros((self.maximum_length, self.model_dimension))
        #只有add_at能正确处理含重复下标索引的加和，直接使用下标索引会出错！
        np.add.at(sum_grad, inverse, upstream_loss_gradient_flat)  # 按 inverse 累加
        self.gradient = sum_grad

    def update(self):
        self.embedding_matrix[self.unique_index] = self.optimizer.get_new_weights(self.embedding_matrix[self.unique_index], self.gradient[self.unique_index])
        self.indexes = None
        self.unique_index = None
        self.gradient = None

#LossLayer是一种独立的Layer
class LossLayer:
    def __init__(self, vocabulary_size: int,
                 batch_size: int,
                 loss_type: Literal['cross_entropy'],
                 reduction: Literal['average', 'sum'],
                 eps: float = 1e-8):
        self.vocabulary_size = vocabulary_size
        self.batch_size = batch_size

        self.input_vector = None
        self.one_hot_vector = None

        self.loss_type = loss_type
        self.loss = None

        self.forwarded = False
        self.backwarded = False

        self.reduction = reduction

        self.mask = None

        self.eps = eps

    def forward(self, input_vector: np.typing.NDArray, one_hot_vector: np.typing.NDArray, padding_mask_bool: np.typing.NDArray):
        #目前只支持cross entropy
        #one_hot_vector的大小为(batch_size, sequence_size, vocabulary_size)
        #input_vector的大小为(batch_size, sequence_size, vocabulary_size)
        self.forwarded = True

        y = one_hot_vector
        self.input_vector = input_vector
        p = input_vector

        self.mask = padding_mask_bool

        self.one_hot_vector = one_hot_vector

        if self.reduction == 'average':
            per_token_loss = -np.sum(y * np.log(p + self.eps), axis=-1) * padding_mask_bool
            self.loss = np.sum(per_token_loss) / (np.sum(padding_mask_bool) + self.eps)
        elif self.reduction == 'sum':
            per_token_loss = -np.sum(y * np.log(p + self.eps), axis=-1) * padding_mask_bool
            self.loss = np.sum(per_token_loss)

        return self.loss
    
    def backward(self):
        self.backwarded = True

        y = self.one_hot_vector
        p = self.input_vector

        gradient = (p - y) * self.mask[..., None]

        if self.reduction == 'average':
            gradient = gradient / (np.sum(self.mask) + self.eps)

        return gradient
    
    def update(self):
        self.one_hot_vector = None
        self.input_vector = None
        self.mask = None
    


class DropoutLayer:
    def __init__(self, dropout_probability: float):
        self.mode: Literal['training', 'reasoning'] = 'training'

        self.dropout_probability = dropout_probability
        self.dropout_map = None
        
        self.forwarded = False
        self.backwarded = False

    def switch(self, mode: Literal['training', 'reasoning']):
        self.mode = mode

    def forward(self, input_tensor: np.typing.NDArray):
        self.forwarded = True
        if self.mode == 'training':
            p = self.dropout_probability
            self.dropout_map = np.random.choice([0, 1], size=input_tensor.shape, p=[p, 1 - p])

            return input_tensor * self.dropout_map / (1 - p)
        elif self.mode == 'reasoning':
            return input_tensor

    def backward(self, upstream_loss_gradient: np.typing.NDArray):
        self.backwarded = True
        if self.mode == 'training':
            p = self.dropout_probability
            return upstream_loss_gradient * self.dropout_map / (1 - p)
        elif self.mode == 'reasoning':
            return upstream_loss_gradient
        
    def update(self):
        self.forwarded = False
        self.backwarded = False

        self.dropout_map = None