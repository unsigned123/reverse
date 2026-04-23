from network import *
import time

utils.gradient_cap = 1.0
chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz𝓟𝓢𝓔'
max_len = 128
vocab_size = len(chars)
import numpy as np_
def generate_padded_random_strings(n_strings=32, max_len=128, seed=None):
    """
    生成随机字符串及其填充后的one-hot编码和mask矩阵
    
    参数:
        n_strings: 字符串数量
        max_len: 每个字符串的最大可能长度（同时也是填充后的统一长度）
        seed: 随机种子
    
    返回:
        strings: 字符串列表，长度为n_strings
        one_hots_padded: 填充后的one-hot矩阵，形状 (n_strings, max_len, vocab_size)
        mask: 填充标记矩阵，形状 (n_strings, max_len)，1表示填充，0表示真实字符
    """
    if seed is not None:
        np_.random.seed(seed)
    
    # 字符集：大小写字母共52个+3特殊字符
    vocab_size = len(chars)
    chars_array = np_.array(list(chars))
    
    # 1. 生成随机长度（范围3到max_len-1）
    lengths = np_.random.randint(3, max_len + 1, size=n_strings)
    
    # 2. 生成所有字符的随机索引
    total_len = np_.sum(lengths)
    char_indices = np_.random.randint(0, 52, size=total_len, dtype=np_.uint8)

    
    # 3. 按长度分割，得到每个字符串的索引数组
    split_points = np_.cumsum(lengths[:-1])
    per_string_indices = np_.split(char_indices, split_points)
    indices_encoder = list()
    indices_decoder = list()
    indices_loss = list()
    for each in per_string_indices:
        each[0] = 54 #eos
        each[-1] = 53 #sos
        #调转过来eos和sos刚刚好各就各位
        indices_encoder.append(each[1:-1])
        indices_decoder.append(each[-1:0:-1]) #去尾
        indices_loss.append(each[-2::-1])  #去头
    #encoder版本，不含sos eos
    #decoder版本，<sos>...
    #loss版本，...<eos>

    # 4. 转换为字符串列表（可选，用于查看原始文本）
    encoder_strings = [''.join(chars_array[idx]) for idx in indices_encoder]
    decoder_strings = [''.join(chars_array[idx]) for idx in indices_decoder]
    loss_strings = [''.join(chars_array[idx]) for idx in indices_loss]
    
    # 5. 准备填充数组和mask
    one_hots_padded_encoder = np_.zeros((n_strings, max_len, vocab_size), dtype=np_.uint8)
    reversed_one_hots_padded_decoder = np_.zeros((n_strings, max_len, vocab_size), dtype=np_.uint8)
    reversed_one_hots_padded_loss = np_.zeros((n_strings, max_len, vocab_size), dtype=np_.uint8)
    mask_encoder = np_.ones((n_strings, max_len), dtype=np_.uint8)  # 初始全1表示填充
    mask_decoder = np_.ones((n_strings, max_len), dtype=np_.uint8)  # 初始全1表示填充
    mask_loss = np_.ones((n_strings, max_len), dtype=np_.uint8)  # 初始全1表示填充
    
    # 6. 生成one-hot并填充
    eye = np_.eye(vocab_size, dtype=np_.uint8)  # 单位矩阵，用于快速生成one-hot
    for i, (indices, l) in enumerate(zip(indices_encoder, lengths)):
        l -= 2
        # 将当前字符串的one-hot矩阵放入填充数组的前l行
        one_hots_padded_encoder[i, :l, :] = eye[indices]
        # 第53个字符为<pad>
        one_hots_padded_encoder[i, l:, :] = eye[np_.ones(max_len - indices.shape[0], dtype=np_.uint8) * 52]
        # 有效位置mask设为0（非填充）
        mask_encoder[i, :l] = 0
    

    for i, (indices, l) in enumerate(zip(indices_decoder, lengths)):
        l -= 1
        #送给decoder的版本不需要eos
        reversed_one_hots_padded_decoder[i, :l, :] = eye[indices]
        reversed_one_hots_padded_decoder[i, l:, :] = eye[np_.ones(max_len - indices.shape[0], dtype=np_.uint8) * 52]
        mask_decoder[i, :l] = 0

    
    for i, (indices, l) in enumerate(zip(indices_loss, lengths)):
        l -= 1
        #送给loss的版本不需要sos
        reversed_one_hots_padded_loss[i, :l, :] = eye[indices]
        reversed_one_hots_padded_loss[i, l:, :] = eye[np_.ones(max_len - indices.shape[0], dtype=np_.uint8) * 52]
        mask_loss[i, :l] = 0
    

    return encoder_strings, decoder_strings, loss_strings,\
           one_hots_padded_encoder, reversed_one_hots_padded_decoder, reversed_one_hots_padded_loss,\
           mask_encoder, mask_decoder, mask_loss
import pickle

def translate(one_hot):
    one_hot = one_hot.argmax(axis=-1)
    output = ''
    for each in one_hot:
        if each == 54:#<eos>
            output += chars[each]
            break
        else:
            output += chars[each] if each != 52 else '<pad>'
    return output

transformer = None

def seq_to_one_hot(sequence):
    
    eye = np_.eye(len(chars), dtype=np_.uint8)  # 单位矩阵，用于快速生成one-hot
    one_hots = np_.zeros((max_len, vocab_size), dtype=np_.uint8)
    indices = []
    for c in sequence:
        indices.append(chars.find(c))

    indices = np_.array(indices)

    length = len(sequence)

    one_hots[:length, :] = eye[indices]
    one_hots[length:, :] = eye[np_.ones(max_len - indices.shape[0], dtype=np_.uint8) * 52]
    one_hots = one_hots.reshape(1, max_len, vocab_size)
    
    mask = np_.ones((1, max_len), dtype=np_.uint8)  # 初始全1表示填充
    mask[0, :length] = 0
    return one_hots, mask

def train():
    transformer: Transformer = Transformer(3, 512, 16, 16, 128, 55, 55, 2e-4, True, 150, 1e-4, 1e-5, 50)
    try:
        with open('model.pkl', 'rb') as f:
            transformer = pickle.load(f)

        transformer.SGDR_learning_rate_max = 1e-5
        transformer.SGDR_learning_rate_min = 1e-7

        transformer.switch('training')

        transformer.set_batch_size(16)
        
    except:
        print('未检测到已训练模型，创建新模型')
        with open('model.pkl', 'wb') as f:
            pickle.dump(transformer, f)
    try:
        current_minimum_loss = math.inf
        for i in range(20000):
            encoder_strings, decoder_strings, loss_strings, one_hots_padded_encoder, reversed_one_hots_padded_decoder,\
                reversed_one_hots_padded_loss, encoder_mask,\
                decoder_mask, loss_mask = generate_padded_random_strings(16, 128)

            #print(encoder_strings)
            #print(decoder_strings)
            #print(loss_strings)
            result = transformer.forward(np.array(one_hots_padded_encoder), np.array(reversed_one_hots_padded_decoder),\
                                         np.array(reversed_one_hots_padded_loss), np.array(encoder_mask), 
                                         np.array(decoder_mask), np.array(loss_mask))
            transformer.backward()
            result = result.get()
            #print(result[0][0, result[0].argpartition(-1, axis=-1)[-1]])
            #print(transformer.decoder_embedding.embedding_matrix)
            if transformer.loss > 1e-8:
                transformer.update()
            if transformer.loss < current_minimum_loss:
                print('loss新低 -> 模型已保存')
                current_minimum_loss = transformer.loss
                with open('model.pkl', 'wb') as f:
                    pickle.dump(transformer, f)
            print(f'第{transformer.SGDR_counter}轮 -> {transformer.loss}')
            print(f'学习率 -> {transformer.learning_rate}')
            print(f'->   {decoder_strings[0]} \n->    {translate(result[0])}\n\n')
            
            if transformer.loss > 12:
                print('模型劣化，训练失败，回退')
                with open('model.pkl', 'rb') as f:
                    transformer = pickle.load(f)

            if transformer.SGDR_counter % 100 == 0:
               time.sleep(30)

    except KeyboardInterrupt:
        print(f'结束训练 -> 共训练{transformer.SGDR_counter}轮 最低loss{current_minimum_loss}')
        with open('model.pkl', 'wb') as f:
            pickle.dump(transformer, f)

def reason():
    with open('model.pkl', 'rb') as f:
        transformer = pickle.load(f)
        transformer.set_batch_size(1)
        transformer.switch('reasoning')
    correct = 0
    for i in range(10):
        encoder_strings, decoder_strings, loss_strings, one_hots_padded_encoder, reversed_one_hots_padded_decoder,\
            reversed_one_hots_padded_loss, encoder_mask,\
            decoder_mask, loss_mask = generate_padded_random_strings(1, 128)

        #print(encoder_strings)
        #print(decoder_strings)
        #print(loss_strings)
        result, _ = seq_to_one_hot('𝓢')
        eye = np.eye(len(chars), dtype=np.uint8)  # 单位矩阵，用于快速生成one-hot
        for j in range(max_len):
            #print(result)
            result = transformer.forward(np.array(one_hots_padded_encoder), result,\
                                            np.array(reversed_one_hots_padded_loss), np.array(encoder_mask), 
                                            np.zeros_like(encoder_mask), np.array(loss_mask))
            if j == max_len - 1:
                break
            result[0, j + 1, :] = eye[result[0, j + 1, :].argmax(axis=-1), 0]
        result = result.get()
        print(decoder_strings[0])
        print(translate(result[0]))
        
        if translate(result[0]) == loss_strings[0]:
            correct += 1

        
    print(f'正确率 -> {correct / 100}')
train()
#reason()

