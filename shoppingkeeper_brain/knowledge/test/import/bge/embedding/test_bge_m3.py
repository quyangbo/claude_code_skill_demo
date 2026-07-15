from pymilvus.model.hybrid import BGEM3EmbeddingFunction

bge_m3_ef = BGEM3EmbeddingFunction(
    model_name=r"G:\models\modelscope\BAAI-bge-m3",  # Specify the model name
    device="cpu",  # Specify the device to use, e.g., 'cpu' or 'cuda:0'
    use_fp16=False,  # Specify whether to use fp16. Set to `False` if `device` is `cpu`.
)

# print(bge_m3_ef)

# 嵌入对象
vector_result = bge_m3_ef.encode_queries(queries=["我是中国人"])

# 1.稠密向量
print(vector_result.get("dense")[0].tolist())

# 2.稀疏向量（{key：token_id,value:权重）
sparse_result = vector_result.get("sparse")
print(sparse_result)
